"""Hold original detached software references until the actual native users exit."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass, field
from threading import Timer
from time import monotonic
from typing import TYPE_CHECKING

from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.time import now_iso
from lagrange_os.runtime.control._state import (
    ControlLease,
    InvocationTicket,
    ProgressionTicket,
    ResourceCloseTicket,
    ResourceUseTicket,
    TerminalTicket,
    _Invocation,
    _Resource,
)
from lagrange_os.runtime.control.daemon_executor import DaemonExecutor

if TYPE_CHECKING:
    from lagrange_os.runtime.control.controller import RuntimeControl

_LOGGER = get_structured_logger(__name__)


@dataclass(frozen=True)
class _GracePeriod:
    deadline: float
    timer: Timer

    @classmethod
    def create(cls, timeout: float, wake: Callable[[], None]) -> _GracePeriod:
        timer = Timer(timeout, wake)
        timer.daemon = True
        return cls(monotonic() + timeout, timer)


@dataclass(frozen=True)
class _GraceTask:
    version: str
    future: Future[object]


@dataclass
class _Grace:
    period: _GracePeriod
    close_periods: dict[str, _GracePeriod] = field(default_factory=dict)
    tasks: dict[str, _GraceTask] = field(default_factory=dict)
    degraded: set[tuple[str, str, str]] = field(default_factory=set)


@dataclass
class _ReceiptBackoff:
    delay: float = 0.25
    next_wake: float = 0.0

    def advance(self, sampled: float) -> None:
        self.next_wake = sampled + self.delay
        self.delay = min(2.0, 2 * self.delay)


@dataclass
class _PendingDispatch:
    submit: Callable[[], None]
    retry: _ReceiptBackoff = field(default_factory=_ReceiptBackoff)


@dataclass
class _PendingTerminalWrite:
    """Keep the writer's opaque original separate from the public Control snapshot."""

    ticket: TerminalTicket
    original: object = field(repr=False)
    retry: _ReceiptBackoff = field(default_factory=_ReceiptBackoff)


class AbandonedControl:
    """Control owns references; provider cleanup always runs outside its lock."""

    def __init__(self, owner: RuntimeControl) -> None:
        self._owner = owner
        self._scopes: dict[str, _Grace] = {}
        self._scene_items: set[tuple[str, str, str]] = set()
        self.abandoned_invocations: dict[int, _Invocation] = {}
        self._controls: dict[int, ControlLease] = {}
        self.abandoned_resources: dict[str, _Resource] = {}
        self._writes: dict[tuple[str, str], Future[bool] | None] = {}
        self._terminal_wakes: set[str] = set()
        self._pending_terminals: dict[str, _PendingTerminalWrite] = {}
        self._dispatch_rechecks: dict[InvocationTicket, _PendingDispatch] = {}
        self._uses: dict[int, ResourceUseTicket] = {}
        self._late_close: dict[str, Callable[[], None]] = {}
        self._pool = DaemonExecutor(max_workers=4, thread_name_prefix="os-software-release")

    def retain_terminal_write(self, ticket: TerminalTicket, original: object) -> None:
        """Keep the timed-out submission until this exact decision settles or retires."""
        with self._owner._lock:
            run = self._owner._state.runs.get(ticket.run_id)
            if run is not None and run.terminal == ticket and not run.terminal_committed:
                self._pending_terminals.setdefault(
                    ticket.run_id, _PendingTerminalWrite(ticket, original)
                )

    def pending_terminal_write(self, ticket: TerminalTicket) -> object | None:
        """Return the submission only to the original terminal decision."""
        with self._owner._lock:
            pending = self._pending_terminals.get(ticket.run_id)
            if pending is None or pending.ticket != ticket:
                return None
            return pending.original

    def _cleanup_expired(self, run_id: str) -> bool:
        budget = self._owner.read_budget(run_id, "cleanup")
        return budget is not None and (
            budget.deadline_delivered
            or budget.deadline_at <= now_iso()
            or budget.attempts >= budget.attempt_limit
        )

    def terminal_write_expired(self, run_id: str) -> bool:
        """An unconfirmed terminal can lose execution authority without losing its ticket."""
        with self._owner._lock:
            return run_id in self._pending_terminals and self._cleanup_expired(run_id)

    def terminal_rechecks(self, sampled: float) -> tuple[bool, tuple[str, ...]]:
        """Stop automatic lookups with cleanup, retaining the original for a later input."""
        with self._owner._lock:
            due = []
            waiting = False
            for run_id, pending in self._pending_terminals.items():
                if self._cleanup_expired(run_id):
                    continue
                if sampled < pending.retry.next_wake:
                    waiting = True
                    continue
                if self._owner.read_budget(run_id, "cleanup") and self._owner.claim_budget_attempt(
                    run_id, "cleanup", now=now_iso()
                ):
                    due.append(run_id)
                    pending.retry.advance(sampled)
            return waiting or bool(due), tuple(due)

    def retain_dispatch_recheck(self, ticket: InvocationTicket, submit: Callable[[], None]) -> bool:
        """Start backoff once per sealed call without renewing an existing schedule."""
        with self._owner._lock:
            call = self._owner._state.invocations.get(ticket.call_id)
            if call is None or call.ticket != ticket or ticket in self._dispatch_rechecks:
                return False
            pending = _PendingDispatch(submit)
            pending.retry.advance(monotonic())
            self._dispatch_rechecks[ticket] = pending
            return True

    def dispatch_rechecks(self, sampled: float) -> tuple[bool, tuple[Callable[[], None], ...]]:
        """Schedule only due writers, without touching planning or unrelated recovery work."""
        with self._owner._lock:
            due = []
            waiting = False
            for ticket, pending in self._dispatch_rechecks.items():
                run_id = ticket.run_id
                if self._cleanup_expired(run_id):
                    continue
                waiting = True
                if sampled < pending.retry.next_wake or (run_id, ticket.call_id) in self._writes:
                    continue
                if self._owner.read_budget(
                    run_id, "cleanup"
                ) and not self._owner.claim_budget_attempt(run_id, "cleanup", now=now_iso()):
                    continue
                pending.retry.advance(sampled)
                due.append(pending.submit)
            return waiting, tuple(due)

    def dispatch_recheck_scheduled(self, ticket: InvocationTicket) -> bool:
        """After cleanup expires only an actual input can initiate a further check."""
        with self._owner._lock:
            return ticket in self._dispatch_rechecks and not self._cleanup_expired(ticket.run_id)

    def _forget_dispatch_locked(self, ticket: InvocationTicket) -> None:
        self._dispatch_rechecks.pop(ticket, None)

    def _forget_terminal_write_locked(self, ticket: TerminalTicket) -> None:
        """Release a definitive or retired ticket while its owner holds the control lock."""
        pending = self._pending_terminals.get(ticket.run_id)
        if pending is not None and pending.ticket == ticket:
            del self._pending_terminals[ticket.run_id]

    def notify_terminal_input(self, run_id: str) -> None:
        """Retain a new event that raced an earlier writer, independently of duplicate submits."""
        with self._owner._lock:
            if (run_id, "terminal") in self._writes:
                self._terminal_wakes.add(run_id)

    def submit_write(
        self, run_id: str, name: str, submit: Callable[[], Future[bool]], wake: Callable[[], None]
    ) -> Future[bool] | None:
        """Share the original write, returning None while its submission is in progress."""
        key = (run_id, name)
        with self._owner._lock:
            if key in self._writes:
                return self._writes[key]
            self._writes[key] = None

        def release() -> bool:
            with self._owner._lock:
                del self._writes[key]
                if name == "terminal" and run_id in self._terminal_wakes:
                    self._terminal_wakes.remove(run_id)
                    return True
                return False

        try:
            future = submit()
        except BaseException:
            if release():
                wake()
            raise
        with self._owner._lock:
            self._writes[key] = future

        def completed(result: Future[bool]) -> None:
            pending = release()
            try:
                progressed = result.result()
            except BaseException as error:
                _LOGGER.error(
                    "Cleanup write failed.",
                    extra=structured_log_extra(
                        run_id=run_id, write_name=name, error_type=type(error).__name__
                    ),
                )
                progressed = False
            if progressed is True or pending:
                wake()

        future.add_done_callback(completed)
        return future

    def terminal_write(self, run_id: str) -> Future[bool] | None:
        """Return the actual terminal writer job submitted by the cleanup pass."""
        with self._owner._lock:
            return self._writes.get((run_id, "terminal"))

    def start_grace(self, run_id: str, timeout: float, wake: Callable[[], None]) -> None:
        with self._owner._lock:
            if run_id in self._scopes:
                return
            period = _GracePeriod.create(timeout, wake)
            self._scopes[run_id] = _Grace(period)
        period.timer.start()

    def expired(self, run_id: str) -> bool:
        with self._owner._lock:
            scope = self._scopes.get(run_id)
            return scope is not None and monotonic() >= scope.period.deadline

    def close_grace_expired(
        self, run_id: str, key: str, timeout: float, wake: Callable[[], None]
    ) -> bool:
        """Keep each resource closure phase's deadline from its first eligible attempt."""
        with self._owner._lock:
            scope = self._scopes[run_id]
            period = scope.close_periods.get(key)
            if period is not None:
                return monotonic() >= period.deadline
            period = scope.close_periods[key] = _GracePeriod.create(timeout, wake)
        period.timer.start()
        return False

    def degraded(self, run_id: str, kind: str, target: str, reason: str) -> None:
        """Record one degraded cleanup or audited operator escape item for diagnostics."""
        with self._owner._lock:
            item = kind, target, reason
            scope = self._scopes.get(run_id)
            if scope is not None:
                scope.degraded.add(item)
            self._scene_items.add(item)

    @staticmethod
    def _facts(items: Iterable[tuple[str, str, str]]) -> dict[str, object]:
        values = tuple(
            dict(kind=kind, target_id=target, reason=reason)
            for kind, target, reason in sorted(items)
        )
        return {"degraded_cleanup": bool(values), "degraded_items": values}

    def facts(self, run_id: str) -> dict[str, object]:
        with self._owner._lock:
            scope = self._scopes.get(run_id)
            return self._facts(scope.degraded if scope else ())

    def scene_facts(self) -> dict[str, object]:
        with self._owner._lock:
            return self._facts(self._scene_items)

    def run_task(
        self,
        run_id: str,
        key: str,
        action: Callable[[], object],
        wake: Callable[[], None],
        *,
        version: str = "",
    ) -> Future[object]:
        """Reuse a live task and rerun a finished task only for newly eligible work."""
        with self._owner._lock:
            scope = self._scopes[run_id]
            current = scope.tasks.get(key)
            if current is not None and (not current.future.done() or current.version == version):
                return current.future
            future: Future[object] = Future()
            scope.tasks[key] = _GraceTask(version, future)
        try:
            self._pool.schedule(future, action)
        except RuntimeError as error:
            if future.set_running_or_notify_cancel():
                future.set_exception(error)
            raise
        future.add_done_callback(lambda _: wake())
        return future

    def task(self, run_id: str, key: str) -> Future[object] | None:
        """Read an existing cleanup task without starting another one."""
        with self._owner._lock:
            task = self._scopes[run_id].tasks.get(key)
            return task.future if task is not None else None

    def detach_task(self, run_id: str, key: str) -> None:
        """Release the slot of the original expired task while its native stack stays owned."""
        future = self.task(run_id, key)
        if future is not None and not future.done():
            self._pool.detach(future)

    def retry_resource_closes(self, run_id: str) -> None:
        """An explicit Close can resume an exited resource attempt within its original budget."""
        with self._owner._lock:
            scope = self._scopes.get(run_id)
            if scope is not None:
                for key, task in tuple(scope.tasks.items()):
                    if key.startswith("close:") and task.future.done():
                        del scope.tasks[key]

    def retire(self, run_id: str) -> None:
        with self._owner._lock:
            scope = self._scopes.pop(run_id, None)
        if scope is not None:
            scope.period.timer.cancel()
            for period in scope.close_periods.values():
                period.timer.cancel()
            for task in scope.tasks.values():
                self._pool.detach(task.future)

    def detach_progression(self, ticket: ProgressionTicket) -> bool:
        with self._owner._lock:
            run = self._owner._state.runs.get(ticket.run_id)
            if run is None or not run.terminal_committed or run.progression != ticket:
                return False
            run.progression = None
            run.progression_thread_id = None
            run.progression_started = run.progression_dirty = False
            return True

    def detach_invocation(self, ticket: InvocationTicket, release_workers: ExitStack) -> bool:
        """Transfer original calls and their accepted control work without waiting for I/O."""
        with self._owner._lock:
            state = self._owner._state
            call = state.invocations.get(ticket.call_id)
            if call is None or call.ticket != ticket:
                return False
            if call.acceptance is not None and call.acceptance.active:
                return False
            queued = None
            if call.dispatched and call.request.device_id is not None:
                control_id = self._owner.calls._reference(call).stop_control_id(
                    phase_by_return=False
                )
                work = self._owner.work.accepted_stop(control_id)
                if work is not None:
                    queued = self._owner.calls.claim_control(ticket.call_id, control_id)
                    if queued is not None:
                        release_workers.callback(
                            work.completion.add_done_callback,
                            lambda _: self._release_unclaimed_stop(queued),
                        )
            controls = [
                lease for lease in state.controls.values() if lease.invocation.ticket == ticket
            ]
            for lease in controls:
                self._controls[lease.token] = state.controls.pop(lease.control_id)
                state.control_threads.pop(lease.token, None)
                self._owner.work.detach_call(lease.kind, lease.control_id, release_workers)
            if call.request.dispatch_token is not None:
                state.dispatches.pop(call.request.dispatch_token, None)
            if controls or (call.dispatched and not call.returned):
                self.abandoned_invocations[ticket.token] = call
            else:
                self._release_users(call.request.resource_ids, ticket.token)
            self._owner.calls.retain_device_query_binding(ticket)
            self._forget_dispatch_locked(ticket)
            state.invocations.pop(ticket.call_id)
            for key, lease in tuple(state.control_claims.items()):
                if lease.invocation.ticket == ticket and lease is not queued:
                    del state.control_claims[key]
            self._owner._input_changed.notify_all()
            return True

    def _release_unclaimed_stop(self, lease: ControlLease) -> None:
        """Release a transferred handle when its executor rejected the original job."""
        with self._owner._lock:
            claims = self._owner._state.control_claims
            if claims.get(lease.control_id) is not lease:
                return
            del claims[lease.control_id]
            self.finish_control(lease)
        self.close_released_resources()

    def finish_invocation(self, ticket: InvocationTicket) -> bool:
        with self._owner._lock:
            call = self.abandoned_invocations.get(ticket.token)
            if call is None or call.ticket != ticket:
                return False
            call.returned = True
            self._finish_call(call)
            return True

    def finish_control(self, lease: ControlLease) -> bool:
        with self._owner._lock:
            if self._controls.get(lease.token) != lease:
                return False
            del self._controls[lease.token]
            call = self.abandoned_invocations[lease.invocation.ticket.token]
            self._finish_call(call)
            return True

    def _finish_call(self, call: _Invocation) -> None:
        if not call.returned or any(
            lease.invocation.ticket == call.ticket for lease in self._controls.values()
        ):
            return
        self.abandoned_invocations.pop(call.ticket.token)
        self._release_users(call.request.resource_ids, call.ticket.token)

    def detach_use(self, use: ResourceUseTicket) -> None:
        with self._owner._lock:
            state = self._owner._state
            if state.resource_uses.get(use.token) == use:
                self._uses[use.token] = state.resource_uses.pop(use.token)
                state.resource_use_threads.pop(use.token, None)

    def finish_use(self, use: ResourceUseTicket) -> bool:
        with self._owner._lock:
            if self._uses.get(use.token) != use:
                return False
            del self._uses[use.token]
            self._release_users(use.resource_ids, use.token)
            return True

    def detach_resource(
        self, key: str, late_close: Callable[[], None] | None, *, first_close_only: bool = False
    ) -> bool:
        with self._owner._lock:
            resource = self._owner._state.resources.get(key)
            if resource is None or resource.closed:
                return False
            # A live physical use, construction, or I/O owned by a live scope
            # continues to block this handle's transfer.
            users = self._uses.keys() | self.abandoned_invocations.keys()
            if resource.users - users:
                return False
            self.abandoned_resources[key] = self._owner._state.resources.pop(key)
            if (
                resource.close_ticket is None
                and late_close is not None
                and not (first_close_only and resource.close_attempts)
            ):
                self._late_close[key] = late_close
            self._reap(key)
        self.close_released_resources()
        return True

    def finish_resource(self, ticket: ResourceCloseTicket) -> bool:
        with self._owner._lock:
            resource = self.abandoned_resources.get(ticket.resource_id)
            if resource is None or resource.close_ticket != ticket:
                return False
            resource.close_ticket = None
            self._reap(ticket.resource_id)
            return True

    def _release_users(self, ids: tuple[str, ...], token: int) -> None:
        for key in ids:
            resource = self.abandoned_resources.get(key) or self._owner._state.resources.get(key)
            if resource is not None:
                resource.users.discard(token)
            self._reap(key)

    def _reap(self, key: str) -> None:
        resource = self.abandoned_resources.get(key)
        if resource is None or resource.users or resource.close_ticket is not None:
            return
        self.abandoned_resources.pop(key)

    def close_released_resources(self) -> None:
        """Transfer the zero-user handles to their closer outside the native ownership lock."""
        with self._owner._lock:
            ready = tuple(
                self._late_close.pop(key)
                for key in tuple(self._late_close)
                if key not in self.abandoned_resources
            )
        for callback in ready:
            self._pool.submit(callback)
