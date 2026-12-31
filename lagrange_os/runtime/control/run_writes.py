"""Serial Run mutations on a fixed owner pool; never share execution or cleanup workers."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Condition, Lock, Thread, local
from time import monotonic
from typing import TYPE_CHECKING, TypeVar, cast

if TYPE_CHECKING:
    from _thread import RLock

_T = TypeVar("_T")
_Scope = str | None
_ACTIVE_WORKER = object()
_OWNER_IDLE_TIMEOUT_S = 0.25


class _OwnerPool:
    """Bounded owner workers draining per-Run mailboxes in arrival order.

    The pool never exceeds ``size`` threads. An owner worker takes one mailbox and
    runs it to empty before taking the next, so a Run is processed by at most one
    worker at a time. Idle workers retire after a short grace and a later mailbox
    wake starts a new worker, keeping thread count bounded without pinning threads
    between bursts.
    """

    def __init__(self, queue: RunWriteQueue, *, size: int) -> None:
        if type(size) is not int or size <= 0:
            raise ValueError("Owner pool size must be a positive integer.")
        self._queue = queue
        self._size = size
        self._condition = Condition()
        self._ready: deque[tuple[_Scope, _Lane]] = deque()
        self._alive = 0
        self._idle = 0
        self._sealed = False

    def schedule(self, scope: _Scope, lane: _Lane) -> None:
        """Make one mailbox runnable; start another owner only below the fixed cap."""
        with self._condition:
            self._ready.append((scope, lane))
            if len(self._ready) > self._idle and self._alive < self._size:
                self._alive += 1
                try:
                    Thread(target=self._run, name="os-run-owner", daemon=True).start()
                except BaseException:
                    self._alive -= 1
                    self._ready.pop()
                    raise
            if self._idle > 0:
                self._condition.notify()

    def seal(self) -> None:
        """Retire idle owners once admission closes; a later message restarts one."""
        with self._condition:
            self._sealed = True
            self._condition.notify_all()

    def _run(self) -> None:
        while True:
            with self._condition:
                self._idle += 1
                try:
                    while not self._ready:
                        if self._sealed:
                            self._alive -= 1
                            return
                        if not self._condition.wait(_OWNER_IDLE_TIMEOUT_S):
                            # A notify that races this timeout can be consumed by
                            # the waiter that is already timing out, so a timeout
                            # alone proves nothing. Recheck readiness under the
                            # lock before retiring; leaving a queued mailbox with
                            # no owner strands its caller forever.
                            if not self._ready:
                                self._alive -= 1
                                return
                    scope, lane = self._ready.popleft()
                finally:
                    self._idle -= 1
            self._queue._run(scope, lane)


@dataclass(frozen=True)
class IdleProof:
    """Opaque admission proof that no local write or append entered during a read."""

    lanes: tuple[tuple[_Scope, int], ...]
    retired_scopes: tuple[str, ...]
    retired_sequence: int


class RunWriterSealed(RuntimeError):
    """The runtime has finished admitting writes and is draining its existing queue."""


class RetryRunWrite(Exception):
    """The provider sealed this commit as absent and the original job can prepare again."""


@dataclass(frozen=True)
class _Write:
    action: Callable[[], object]
    result: Future[object]
    notify_idle: bool
    stamp_out: list[int] | None = None


@dataclass
class _Lane:
    stamp: int
    work: deque[_Write] = field(default_factory=deque)
    worker: object | None = None
    appends: int = 0

    @property
    def idle(self) -> bool:
        return self.worker is None and not self.work and self.appends == 0


class RunWriteQueue:
    """Local FIFO admission for each Run and for the Runtime scope."""

    def __init__(
        self,
        *,
        limit: int = 4096,
        on_idle: Callable[[_Scope], None] | None = None,
        control_lock: RLock | None = None,
        has_live_scope: Callable[[str], bool] | None = None,
        max_workers: int = 8,
    ) -> None:
        # The queue stamps and the physical guard claim share one critical section.
        # Jobs, storage and settlement callbacks run after leaving it.
        self._lock = control_lock if control_lock is not None else Lock()
        self._pool = _OwnerPool(self, size=max_workers)
        self._limit = limit
        self._lanes: dict[_Scope, _Lane] = {}
        self._sequence = 0
        self._retired_sequence = 0
        self._queued = 0
        self._sealed = False
        self._closing: tuple[float, float] | None = None
        self._current = local()
        self._on_idle = on_idle
        self._has_live_scope = has_live_scope

    def _advance(self, lane: _Lane) -> None:
        self._sequence += 1
        lane.stamp = self._sequence

    def _lane(self, scope: _Scope) -> _Lane:
        lane = self._lanes.get(scope)
        if lane is None:
            lane = self._lanes[scope] = _Lane(0)
            self._advance(lane)
            if scope is not None and self._has_live_scope and not self._has_live_scope(scope):
                self._retired_sequence += 1
        return lane

    def owns(self, scope: _Scope) -> bool:
        """Tell whether the caller is already running a write on this scope."""
        return getattr(self._current, "lane", None) is not None and self._current.scope == scope

    def lane_idle_stamp(self, scope: _Scope) -> int | None:
        """Return the scope's stamp when idle, or None while writes or appends are active."""
        with self._lock:
            lane = self._lanes.get(scope)
            if lane is None:
                return 0
            return lane.stamp if lane.idle else None

    def begin_close(self, timeout_s: float) -> None:
        """Limit recovery of unresolved writes after the first Runtime cutoff."""
        with self._lock:
            if self._closing is None:
                self._closing = monotonic(), timeout_s

    def retry_timeout(self, timeout_s: float, *, started_at: float) -> float:
        """Allow live recovery and cap additional waits by the original close grace."""
        with self._lock:
            closing = self._closing
        if closing is None:
            return timeout_s
        close_started_at, grace_s = closing
        # Late physical proof can fund a new write even after the first grace.
        remaining = max(started_at, close_started_at) + grace_s - monotonic()
        if remaining <= 0:
            raise TimeoutError("Runtime closed before the original storage write was resolved.")
        return min(timeout_s, remaining)

    def _run_write(self, action: Callable[[], _T]) -> _T:
        started_at = monotonic()
        while True:
            try:
                return action()
            except RetryRunWrite:
                self.retry_timeout(1.0, started_at=started_at)

    def call(self, scope: _Scope, action: Callable[[], _T]) -> _T:
        """Run the entire read, preparation and write as one ordered job."""
        if self.owns(scope):
            return self._run_write(action)
        if getattr(self._current, "lane", None) is not None:
            raise RuntimeError("A Run writer cannot wait for another Run writer.")
        return self.submit(scope, action).result()

    def call_with_stamp(
        self,
        scope: _Scope,
        action: Callable[[bool], _T],
        *,
        seed_stamp: int | None = None,
    ) -> tuple[_T, int]:
        """Run one ordered write job, proving whether the lane stayed idle since ``seed_stamp``."""
        if self.owns(scope):
            with self._lock:
                lane = self._lanes.get(scope)
                valid = (
                    seed_stamp is not None
                    and lane is not None
                    and lane.stamp == seed_stamp
                    and not lane.work
                    and lane.appends == 0
                )
            value = self._run_write(lambda: action(valid))
            with self._lock:
                lane = self._lanes.get(scope)
                return value, lane.stamp if lane is not None else 0
        if getattr(self._current, "lane", None) is not None:
            raise RuntimeError("A Run writer cannot wait for another Run writer.")
        valid_box = [False]
        stamp_box = [0]
        self._current.pending_stamp = (seed_stamp, valid_box, stamp_box)
        try:
            future = self.submit(scope, lambda: action(valid_box[0]))
        finally:
            self._current.pending_stamp = None
        return future.result(), stamp_box[0]

    def submit(
        self, scope: _Scope, action: Callable[[], _T], *, notify_idle: bool = True
    ) -> Future[_T]:
        """Notify on drain for ordinary jobs or a cleanup job that returns True for progress."""
        return self._submit(scope, action, draining=False, notify_idle=notify_idle)

    def submit_message(self, scope: _Scope, action: Callable[[], _T]) -> Future[_T]:
        """Settle durable queue work even after ordinary write producers are sealed."""
        return self._submit(scope, action, draining=True, notify_idle=True)

    def _submit(
        self, scope: _Scope, action: Callable[[], _T], *, draining: bool, notify_idle: bool
    ) -> Future[_T]:
        result: Future[object] = Future()
        stamped = getattr(self._current, "pending_stamp", None)
        if stamped is not None:
            self._current.pending_stamp = None
        should_schedule = False
        with self._lock:
            if self._sealed and not draining:
                raise RunWriterSealed("Run write admission has closed.")
            if self._queued >= self._limit:
                raise BufferError("Run write queue capacity exhausted.")
            stamp_out: list[int] | None = None
            if stamped is not None:
                seed_stamp, valid_box, stamp_box = stamped
                existing = self._lanes.get(scope)
                valid_box[0] = seed_stamp is not None and (
                    (existing is None and seed_stamp == 0)
                    or (existing is not None and existing.idle and existing.stamp == seed_stamp)
                )
                stamp_out = stamp_box
            lane = self._lane(scope)
            lane.work.append(_Write(action, result, notify_idle, stamp_out=stamp_out))
            self._queued += 1
            self._advance(lane)
            if lane.worker is None:
                lane.worker = _ACTIVE_WORKER
                should_schedule = True
        if should_schedule:
            try:
                self._pool.schedule(scope, lane)
            except BaseException as exc:
                orphaned: list[_Write] = []
                with self._lock:
                    if lane.work and lane.work[-1].result is result:
                        lane.work.pop()
                        self._queued -= 1
                    elif any(item.result is result for item in lane.work):
                        lane.work = deque(item for item in lane.work if item.result is not result)
                        self._queued -= 1
                    if lane.work:
                        orphaned = list(lane.work)
                        lane.work.clear()
                        self._queued -= len(orphaned)
                    self._advance(lane)
                    lane.worker = None
                    self._prune_detached(scope, lane)
                for item in orphaned:
                    if item.result.set_running_or_notify_cancel():
                        item.result.set_exception(exc)
                raise
        return cast(Future[_T], result)

    def _run(self, scope: _Scope, lane: _Lane) -> None:
        notify_idle = False
        while True:
            with self._lock:
                write = lane.work.popleft()
            drained, should_notify = self._execute(scope, lane, write)
            notify_idle |= should_notify
            if drained:
                if notify_idle and self._on_idle is not None:
                    self._on_idle(scope)
                return

    def _execute(self, scope: _Scope, lane: _Lane, write: _Write) -> tuple[bool, bool]:
        self._current.scope = scope
        self._current.lane = lane
        value: object = None
        error: BaseException | None = None
        running = write.result.set_running_or_notify_cancel()
        if running:
            try:
                value = self._run_write(write.action)
            except BaseException as failure:
                error = failure
        with self._lock:
            self._queued -= 1
            self._advance(lane)
            if write.stamp_out is not None:
                write.stamp_out[0] = lane.stamp
            retired = not lane.work
            if retired:
                lane.worker = None
                self._current.lane = None
                self._prune_detached(scope, lane)
        try:
            if running:
                if error is None:
                    write.result.set_result(value)
                else:
                    write.result.set_exception(error)
        finally:
            self._current.lane = None
        return retired, write.notify_idle or value is True

    @contextmanager
    def appending(self, scope: _Scope) -> Iterator[None]:
        """Fence dispatch proofs during an append and wake evidence readers on actual exit."""
        with self._lock:
            if self._sealed:
                raise RunWriterSealed("Run write admission has closed.")
            lane = self._lane(scope)
            lane.appends += 1
            self._advance(lane)
        try:
            yield
        finally:
            with self._lock:
                lane.appends -= 1
                self._advance(lane)
                idle = lane.idle
                self._prune_detached(scope, lane)
            if idle and self._on_idle is not None:
                self._on_idle(scope)

    def _prune_detached(self, scope: _Scope, lane: _Lane) -> None:
        if (
            scope is not None
            and lane.idle
            and self._has_live_scope is not None
            and not self._has_live_scope(scope)
        ):
            del self._lanes[scope]

    def idle(self, scopes: tuple[_Scope, ...]) -> bool:
        """Check that these original write owners and their append calls have exited."""
        with self._lock:
            return all(scope not in self._lanes or self._lanes[scope].idle for scope in scopes)

    def idle_proof(
        self, scopes: tuple[_Scope, ...], *, allow_retired: bool = False
    ) -> IdleProof | None:
        """Snapshot local admission before an independent canonical storage read."""
        with self._lock:
            lanes = []
            retired = []
            for scope in scopes:
                if (
                    scope is not None
                    and self._has_live_scope is not None
                    and not self._has_live_scope(scope)
                ):
                    if not allow_retired or scope in self._lanes:
                        return None
                    retired.append(scope)
                    continue
                lane = self._lane(scope)
                if not lane.idle:
                    return None
                lanes.append((scope, lane.stamp))
            return IdleProof(tuple(lanes), tuple(retired), self._retired_sequence)

    def use_idle_proof(self, proof: IdleProof, action: Callable[[], _T]) -> _T | None:
        """Run a local Control claim after confirming nothing entered during the read."""
        with self._lock:
            is_live = self._has_live_scope
            # A detached Inbox writer can start and exit without leaving a lane.
            if proof.retired_scopes and (
                proof.retired_sequence != self._retired_sequence
                or is_live is None
                or any(is_live(scope) or scope in self._lanes for scope in proof.retired_scopes)
            ):
                return None
            for scope, stamp in proof.lanes:
                lane = self._lanes.get(scope)
                if lane is None or not lane.idle or lane.stamp != stamp:
                    return None
            return action()

    def forget(self, scope: str) -> None:
        """Retire an idle lane and invalidate every previously issued proof."""
        with self._lock:
            lane = self._lanes.get(scope)
            if lane is not None and lane.idle:
                del self._lanes[scope]

    def seal(self) -> bool:
        """Seal ordinary producers once the durable message pump drains."""
        with self._lock:
            self._sealed = True
            drained = all(lane.idle for lane in self._lanes.values())
        self._pool.seal()
        return drained

    @property
    def drained(self) -> bool:
        """Expose actual exit without taking ownership of pending calls."""
        with self._lock:
            return all(lane.idle for lane in self._lanes.values())
