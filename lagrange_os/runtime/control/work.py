"""Finite event workers for recovery, settlement and committed-record delivery.

The registry shares RuntimeControl's short lock. Executors only run callbacks
after a claim has been returned, and each purpose has independent capacity.
"""

from __future__ import annotations

from _thread import RLock
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass, field
from threading import Thread, current_thread, get_ident
from typing import Literal, cast

from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.runtime.control.daemon_executor import DaemonExecutor

_LOGGER = get_structured_logger(__name__)

ScopeWorkKind = Literal["cleanup", "recovery", "delivery", "start"]
CallWorkKind = Literal["stop", "query", "verification"]
WorkKind = Literal["cleanup", "recovery", "delivery", "start", "stop", "query", "verification"]
_KINDS: tuple[WorkKind, ...] = (
    "cleanup",
    "recovery",
    "delivery",
    "start",
    "stop",
    "query",
    "verification",
)
_SCOPE_KINDS: tuple[ScopeWorkKind, ...] = ("cleanup", "recovery", "delivery", "start")


@dataclass(frozen=True)
class WorkTicket:
    """One original event owner; its Future is never completed under control."""

    kind: WorkKind
    scope_id: str
    token: int
    completion: Future[object] = field(repr=False, compare=False)
    action: Callable[[], object] | None = field(default=None, repr=False, compare=False)
    owner_scope: str = field(kw_only=True)


class WorkAdmissionSealed(RuntimeError):
    """A work kind has stopped accepting new events."""


@dataclass
class _Work:
    ticket: WorkTicket
    dirty: bool = False
    thread: Thread | None = None
    release_native: Callable[[], None] | None = None


class WorkRegistry:
    """Private control metadata for finite non-planning event consumers."""

    def __init__(self, lock: RLock, *, capacity: int = 128) -> None:
        self._lock = lock
        self._capacity = capacity
        self._sequence = 0
        self._owners: dict[tuple[WorkKind, str], _Work] = {}
        self._failed: dict[tuple[WorkKind, str], WorkTicket] = {}
        self._capacity_pressure: set[WorkKind] = set()
        self._capacity_handoffs: dict[WorkKind, int | None] = {}
        self._actual_threads: dict[tuple[int, Thread], tuple[WorkKind, str]] = {}
        self._exiting_notifications = 0
        self._idle_seal_continuations: dict[WorkKind, str] = {}
        self._recovery_storage_threads: set[Thread] = set()
        self._recovery_storage_sealing = False
        self._closed = False
        self._sealed_kinds: set[WorkKind] = set()

    def request(
        self,
        kind: WorkKind,
        scope_id: str,
        *,
        action: Callable[[], object] | None = None,
        owner_scope: str | None = None,
        refresh: bool = False,
    ) -> tuple[WorkTicket, bool]:
        """Coalesce a new event into its actual owner, retaining the dirty handoff."""
        if kind not in _KINDS or type(scope_id) is not str or not scope_id:
            raise ValueError("A known work purpose and original scope are required.")
        owner_scope = scope_id if kind in _SCOPE_KINDS else owner_scope
        if type(owner_scope) is not str or not owner_scope:
            raise ValueError("Original call work requires its actual owning scope.")
        with self._lock:
            if kind in self._sealed_kinds:
                raise WorkAdmissionSealed(f"{kind} no longer accepts work.")
            if self._closed:
                raise WorkAdmissionSealed("Control workers are closed.")
            key = kind, scope_id
            if (owner := self._owners.get(key)) is not None:
                if owner.ticket.owner_scope != owner_scope:
                    raise ValueError("Work identity cannot change its original owning scope.")
                if kind in _SCOPE_KINDS or refresh:
                    owner.dirty = True
                return owner.ticket, False
            if (
                sum(item[0] == kind for item in self._owners.keys() | self._failed.keys())
                >= self._capacity
                and key not in self._failed
            ):
                self._capacity_pressure.add(kind)
                raise BufferError("Control event capacity exhausted.")
            previous = self._failed.get(key)
            if previous is not None and previous.owner_scope != owner_scope:
                raise ValueError("Failed work cannot change its original owning scope.")
            if previous is not None and kind not in _SCOPE_KINDS:
                action = previous.action
            self._sequence += 1
            ticket = WorkTicket(
                kind, scope_id, self._sequence, Future(), action, owner_scope=owner_scope
            )
            self._owners[key] = _Work(ticket)
            self._failed.pop(key, None)
            return ticket, True

    def start(
        self, ticket: WorkTicket, *, release_native: Callable[[], None] | None = None
    ) -> bool:
        """Mark the actual worker thread before calling its bounded event handler."""
        with self._lock:
            owner = self._owners.get((ticket.kind, ticket.scope_id))
            if owner is None or owner.ticket != ticket or owner.thread is not None:
                return False
            owner.thread = current_thread()
            owner.release_native = release_native
            self._actual_threads[ticket.token, owner.thread] = (ticket.kind, ticket.owner_scope)
            owner.dirty = False
            return True

    def leave(self, ticket: WorkTicket) -> None:
        """Record actual worker exit after all synchronous Future callbacks return."""
        with self._lock:
            self._actual_threads.pop((ticket.token, current_thread()), None)

    def begin_exit_notification(self) -> None:
        """Keep active-work tracking across leave() and worker-exit callbacks."""
        with self._lock:
            self._exiting_notifications += 1

    def finish_exit_notification(self) -> bool:
        """Record exit-notification completion and report whether active work settled."""
        with self._lock:
            self._recovery_storage_threads.discard(current_thread())
            if self._exiting_notifications > 0:
                self._exiting_notifications -= 1
            return not self._has_active_work_locked()

    def finish(self, ticket: WorkTicket, *, failed: bool = False) -> bool:
        """Reschedule when an event arrived during this actual pass."""
        with self._lock:
            key = ticket.kind, ticket.scope_id
            owner = self._owners.get(key)
            if owner is None or owner.ticket != ticket:
                return False
            if owner.thread is not current_thread():
                raise ValueError("Only the actual event worker may release its owner.")
            owner.thread = None
            if owner.dirty:
                return True
            if failed:
                self._failed[key] = ticket
            del self._owners[key]
            if not failed and ticket.kind in self._capacity_pressure:
                self._capacity_handoffs.setdefault(ticket.kind, None)
            return False

    def take_capacity_pressure(self, kind: WorkKind) -> bool:
        """Consume one rejected-admission signal only when this kind has a free slot."""
        with self._lock:
            if kind not in self._capacity_handoffs or self._capacity_handoffs[kind] is not None:
                return False
            self._capacity_pressure.discard(kind)
            self._capacity_handoffs[kind] = get_ident()
            return True

    def finish_capacity_handoff(self, kind: WorkKind, *, failed: bool = False) -> None:
        """Release actual handoff work; its source responsibilities remain with Control."""
        with self._lock:
            if self._capacity_handoffs.get(kind) != get_ident():
                raise ValueError("Only the actual capacity handoff may release its owner.")
            del self._capacity_handoffs[kind]
            if failed:
                self._capacity_pressure.add(kind)

    def revoke_unstarted(self, ticket: WorkTicket) -> bool:
        """Retain a failed handoff only if no actual worker acquired the original owner."""
        with self._lock:
            key = ticket.kind, ticket.scope_id
            owner = self._owners.get(key)
            if owner is None or owner.ticket != ticket or owner.thread is not None:
                return False
            self._failed[key] = ticket
            del self._owners[key]
            return True

    def accepted_stop(self, control_id: str) -> WorkTicket | None:
        """Only admitted work owns delivery, not a failed submission."""
        with self._lock:
            work = self._owners.get(("stop", control_id))
            return work.ticket if work is not None else None

    def detach_call(self, kind: CallWorkKind, scope_id: str, release_workers: ExitStack) -> None:
        """Transfer registry ownership now and free the original worker after Control unlocks."""
        with self._lock:
            key = kind, scope_id
            self._failed.pop(key, None)
            work = self._owners.get(key)
            if work is None or work.thread is None:
                return
            del self._owners[key]
            self._actual_threads.pop((work.ticket.token, work.thread), None)
            if work.release_native is not None:
                release_workers.callback(work.release_native)

    def _retire_recovery_locked(self, run_id: str) -> None:
        """Retire this Run's retry, leaving actual storage users to exit normally."""
        self._failed.pop(("recovery", run_id), None)
        if owner := self._owners.get(("recovery", run_id)):
            ticket = owner.ticket
            ticket.completion.add_done_callback(lambda _: self.forget_failed(ticket))

    def forget_failed(self, ticket: WorkTicket) -> None:
        """Discard one failed admission after its scope took ownership of the ending."""
        with self._lock:
            key = ticket.kind, ticket.scope_id
            if self._failed.get(key) == ticket:
                del self._failed[key]

    def owns_thread(self, thread_id: int) -> bool:
        """Identify real event execution for lifecycle self-wait rejection."""
        with self._lock:
            return (
                any(actual.ident == thread_id for _, actual in self._actual_threads)
                or thread_id in self._capacity_handoffs.values()
            )

    def pending(self, scope_id: str | None = None) -> tuple[WorkTicket, ...]:
        """Read real owners and failed handoffs retained for an explicit later event."""
        with self._lock:
            tickets = (*self._failed.values(), *(owner.ticket for owner in self._owners.values()))
            return tuple(
                ticket for ticket in tickets if scope_id is None or ticket.scope_id == scope_id
            )

    def has_scope_work(
        self,
        scope_ids: frozenset[str],
        *,
        include_delivery: bool = True,
        include_capacity_handoffs: bool = True,
    ) -> bool:
        """Keep original ownership through queued work, failed handoffs and actual callbacks."""
        with self._lock:
            return bool(
                (
                    include_capacity_handoffs
                    and any(
                        include_delivery or kind != "delivery" for kind in self._capacity_handoffs
                    )
                )
                or any(
                    scope in scope_ids and (include_delivery or kind != "delivery")
                    for kind, scope in self._actual_threads.values()
                )
                or any(
                    ticket.owner_scope in scope_ids
                    and (include_delivery or ticket.kind != "delivery")
                    for ticket in (
                        *self._failed.values(),
                        *(owner.ticket for owner in self._owners.values()),
                    )
                )
            )

    def is_idle(self) -> bool:
        """Observe actual workers and retained duties without sealing further work."""
        with self._lock:
            return not (
                self._owners or self._failed or self._capacity_handoffs or self._actual_threads
            )

    def has_active_work(self) -> bool:
        """Report whether queued/running workers or exit notifications are still advancing."""
        with self._lock:
            return self._has_active_work_locked()

    def _has_active_work_locked(self) -> bool:
        return bool(
            self._owners
            or self._capacity_handoffs
            or self._actual_threads
            or self._exiting_notifications
        )

    def close_if_idle(self) -> bool:
        """Seal event submission only after all actual handlers have returned."""
        with self._lock:
            if self._owners or self._failed or self._capacity_handoffs or self._actual_threads:
                return False
            self._closed = True
            return True

    def seal_admission(self) -> None:
        """Reject new submissions while existing claimed workers retain their ownership."""
        with self._lock:
            self._closed = True

    def seal_kind(
        self,
        kind: WorkKind,
        *,
        only_when_idle: bool = False,
        resume_cleanup_scope: str | None = None,
    ) -> bool:
        """Seal one kind, optionally requiring its original work and notifications to exit."""
        with self._lock:
            idle = self._kind_idle_locked(kind)
            if only_when_idle and (
                not idle or self._exiting_notifications or self._capacity_handoffs
            ):
                if resume_cleanup_scope is not None:
                    original = self._idle_seal_continuations.setdefault(kind, resume_cleanup_scope)
                    if original != resume_cleanup_scope:
                        raise ValueError("An idle seal cannot change its original cleanup scope.")
                return False
            self._idle_seal_continuations.pop(kind, None)
            self._sealed_kinds.add(kind)
            return idle

    def claim_recovery_storage(self) -> bool:
        """Retain this worker's storage duty through its actual exit notification.

        A worker still projecting only its budget may lose this claim to final sealing;
        it must then return without starting storage work. An existing claim remains valid.
        """
        with self._lock:
            thread = current_thread()
            if thread in self._recovery_storage_threads:
                return True
            if "recovery" in self._sealed_kinds or self._closed:
                return False
            self._recovery_storage_threads.add(thread)
            return True

    def seal_recovery_storage(self, *, resume_cleanup_scope: str) -> bool:
        """Seal after actual storage duties exit, allowing late budget-only projection."""
        with self._lock:
            self._recovery_storage_sealing = True
            return self.seal_kind(
                "recovery", only_when_idle=True, resume_cleanup_scope=resume_cleanup_scope
            )

    def resume_idle_seals(self) -> tuple[WorkTicket, ...]:
        """Claim each retained cleanup once after its actual seal blockers have exited."""
        with self._lock:
            if self._exiting_notifications or self._capacity_handoffs or self._closed:
                return ()
            continuations = []
            for kind, scope in tuple(self._idle_seal_continuations.items()):
                if not self._kind_idle_locked(kind):
                    continue
                key = "cleanup", scope
                if (
                    key not in self._owners.keys() | self._failed.keys()
                    and sum(
                        item[0] == "cleanup" for item in self._owners.keys() | self._failed.keys()
                    )
                    >= self._capacity
                ):
                    self._capacity_pressure.add("cleanup")
                    continue
                ticket, created = self.request("cleanup", scope)
                del self._idle_seal_continuations[kind]
                if created:
                    continuations.append(ticket)
            return tuple(continuations)

    def _kind_idle_locked(self, kind: WorkKind) -> bool:
        if kind == "recovery" and self._recovery_storage_sealing:
            return not (
                self._recovery_storage_threads
                or kind in self._capacity_handoffs
                or any(key[0] == kind for key in self._failed)
            )
        return (
            kind not in self._capacity_handoffs
            and all(key[0] != kind for key in self._owners.keys() | self._failed.keys())
            and all(active != kind for active, _ in self._actual_threads.values())
        )


class RuntimeWorkDispatcher:
    """Run event-driven control work with capacity separate from model execution."""

    def __init__(
        self,
        registry: WorkRegistry,
        handlers: Mapping[ScopeWorkKind, Callable[[str], None]],
        *,
        workers_per_kind: int = 2,
        on_capacity_released: Callable[[WorkKind], None] | None = None,
        on_worker_exit: Callable[[WorkTicket], None] | None = None,
        on_work_settled: Callable[[], None] | None = None,
    ) -> None:
        if set(handlers) != set(_SCOPE_KINDS) or workers_per_kind < 1:
            raise ValueError("Every control purpose requires a handler and positive capacity.")
        self._registry = registry
        self._handlers = dict(handlers)
        self._on_capacity_released = on_capacity_released
        self._on_worker_exit = on_worker_exit
        self._on_work_settled = on_work_settled
        self._executors = {
            kind: DaemonExecutor(max_workers=workers_per_kind, thread_name_prefix=f"os-{kind}")
            for kind in _KINDS
        }

    def submit(self, kind: ScopeWorkKind, scope_id: str) -> Future[None]:
        """Notify one real event; repeated calls do not start concurrent scope handlers."""
        ticket, owner = self._registry.request(kind, scope_id)
        if owner:
            self._schedule(ticket)
        return cast(Future[None], ticket.completion)

    def submit_call(
        self,
        kind: CallWorkKind,
        call_id: str,
        action: Callable[[], object],
        *,
        run_id: str,
        refresh: bool = False,
    ) -> Future[object]:
        """Only state consumers may coalesce new input. Original calls execute once."""
        ticket, owner = self._registry.request(
            kind, call_id, action=action, owner_scope=run_id, refresh=refresh
        )
        if owner:
            self._schedule(ticket)
        return ticket.completion

    def _schedule(self, ticket: WorkTicket) -> None:
        try:
            self._executors[ticket.kind].submit(self._run, ticket)
        except BaseException as exc:
            if self._registry.revoke_unstarted(ticket):
                ticket.completion.set_exception(exc)
                raise
            # submit may have handed the original to an actual worker before raising.
            # That worker alone completes its Future and releases its slot.

    def _run(self, ticket: WorkTicket) -> None:
        release_native = None
        if ticket.kind in {"stop", "query", "verification"}:
            releases = ExitStack()
            self._executors[ticket.kind].detach_thread(current_thread(), releases)
            release_native = releases.close
        if not self._registry.start(ticket, release_native=release_native):
            return
        result: object = None
        try:
            if ticket.action is not None:
                result = ticket.action()
            elif ticket.kind in {"cleanup", "recovery", "delivery", "start"}:
                self._handlers[cast(ScopeWorkKind, ticket.kind)](ticket.scope_id)
            else:
                raise ValueError("An original control call requires its fixed action handle.")
        except BaseException as exc:
            if self._registry.finish(ticket, failed=True):
                self._schedule(ticket)
            else:
                ticket.completion.set_exception(exc)
        else:
            self._complete_pass(ticket, result)
        finally:
            try:
                self._notify_capacity(ticket.kind)
            finally:
                self._registry.begin_exit_notification()
                try:
                    self._registry.leave(ticket)
                    self._notify_exit(ticket)
                finally:
                    settled = self._registry.finish_exit_notification()
                for continuation in self._registry.resume_idle_seals():
                    self._schedule(continuation)
                if settled:
                    self._notify_settled()

    def _complete_pass(self, ticket: WorkTicket, result: object = None) -> None:
        again = self._registry.finish(ticket)
        if again:
            self._schedule(ticket)
        else:
            ticket.completion.set_result(result)

    def _notify_capacity(self, kind: WorkKind) -> None:
        if not self._registry.take_capacity_pressure(kind):
            return
        failed = False
        try:
            if self._on_capacity_released is not None:
                self._on_capacity_released(kind)
        except Exception as error:
            failed = True
            _LOGGER.error(
                "Original control event handoff failed after capacity release.",
                extra=structured_log_extra(
                    work_kind=kind,
                    error_type=type(error).__name__,
                ),
            )
        finally:
            self._registry.finish_capacity_handoff(kind, failed=failed)

    def _notify_exit(self, ticket: WorkTicket) -> None:
        """Notify after actual handler, Future callbacks and capacity handoff have exited."""
        if self._on_worker_exit is None:
            return
        try:
            self._on_worker_exit(ticket)
        except Exception as error:
            _LOGGER.error(
                "Actual control worker exit notification remains pending.",
                extra=structured_log_extra(
                    work_kind=ticket.kind,
                    scope_id=ticket.scope_id,
                    error_type=type(error).__name__,
                ),
            )

    def _notify_settled(self) -> None:
        """Signal close waiters once all workers and their exit notifications finish."""
        if self._on_work_settled is None:
            return
        try:
            self._on_work_settled()
        except Exception as error:
            _LOGGER.error(
                "Control work settlement notification failed.",
                extra=structured_log_extra(error_type=type(error).__name__),
            )

    def close(self) -> bool:
        """Close idle executors without joining a worker from its own callback."""
        if not self._registry.close_if_idle():
            return False
        for executor in self._executors.values():
            executor.shutdown(wait=False)
        return True
