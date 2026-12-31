"""Original calls, incoming result ownership and actual commit I/O under the Runtime control
lock.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from math import isfinite
from threading import get_ident
from time import monotonic
from typing import TYPE_CHECKING

from lagrange_os.runtime.control._state import (
    AcceptanceDisposition,
    AcceptanceTicket,
    ControlLease,
    DispatchTicket,
    InvocationReference,
    InvocationRequest,
    InvocationTicket,
    ResourceCloseTicket,
    _ancestor_ids,
    _device_matches,
    _diagnostic_action,
    _diagnostic_scope,
    _Dispatch,
    _execution_blocked,
    _identity,
    _Invocation,
    _is_descendant,
    _revision,
    _unflushed_local_guards,
    _validate_request,
)
from lagrange_os.runtime.control.errors import (
    InvocationAdmissionSealed,
    InvocationInputPending,
    ResultBindingRetired,
)

if TYPE_CHECKING:
    from lagrange_os.runtime.control.controller import RuntimeControl


class InvocationControl:
    """Original calls, incoming result ownership and actual commit I/O under the Runtime
    control lock.
    """

    def __init__(self, owner: RuntimeControl) -> None:
        self._owner = owner

    def has_dispatch_capacity(self, *, verification: bool = False) -> bool:
        """Count reserved handlers and actual calls once per original dispatch chain."""
        with self._owner._lock:
            active = {
                ("dispatch", call.request.dispatch_token)
                if call.request.dispatch_token is not None
                else ("call", call.ticket.call_id)
                for call in self._owner._state.invocations.values()
                if call.dispatched
                and not call.returned
                and (call.request.kind == "verification") == verification
            }
            if not verification:
                active.update(("dispatch", token) for token in self._owner._state.dispatches)
            return len(active) < (
                self._owner._control_limit if verification else self._owner._invocation_limit
            )

    def reserve_dispatch(
        self, run_id: str, execution_id: str, *, deadline: float | None = None
    ) -> DispatchTicket | None:
        """Reserve before Action entry, or atomically retain its original progression wait."""
        _identity(execution_id)
        if deadline is not None and (type(deadline) not in {int, float} or not isfinite(deadline)):
            raise ValueError("Dispatch requires a finite original deadline.")
        with self._owner._lock:
            if (
                _execution_blocked(self._owner._state, run_id)
                and not _diagnostic_action(self._owner._state, run_id, execution_id)
            ) or (deadline is not None and monotonic() >= deadline):
                raise InvocationAdmissionSealed("Dispatch admission is sealed.")
            if self.find_dispatch(run_id, execution_id) is not None:
                raise ValueError("Original dispatch already has an actual owner.")
            if not self.has_dispatch_capacity():
                self._owner._run(run_id).progression_dirty = True
                return None
            ticket = DispatchTicket(
                run_id,
                execution_id,
                self._owner._generation(run_id),
                self._owner._next(),
                get_ident(),
                deadline,
            )
            self._owner._state.dispatches[ticket.token] = _Dispatch(ticket)
            return ticket

    def find_dispatch(self, run_id: str, execution_id: str) -> DispatchTicket | None:
        """Locate the actual enclosing handler; this lookup grants no invocation permission."""
        with self._owner._lock:
            return next(
                (
                    item.ticket
                    for item in self._owner._state.dispatches.values()
                    if (item.ticket.run_id, item.ticket.execution_id) == (run_id, execution_id)
                ),
                None,
            )

    def release_dispatch(self, ticket: DispatchTicket) -> bool:
        """Release the Action handler's capacity after it actually exits."""
        with self._owner._lock:
            original = self._owner._state.dispatches.get(ticket.token)
            if original is None or original.ticket != ticket:
                return False
            del self._owner._state.dispatches[ticket.token]
            self._owner._input_changed.notify_all()
            return True

    def _bind_dispatch(self, request: InvocationRequest) -> None:
        """Bind one original invocation to its Action's reservation."""
        if request.dispatch_token is None:
            return
        original = self._owner._state.dispatches.get(request.dispatch_token)
        if original is None or original.ticket.run_id != request.run_id:
            raise InvocationAdmissionSealed("Original dispatch reservation is unavailable.")
        if original.ticket.generation != self._owner._generation(request.run_id):
            raise InvocationAdmissionSealed("Original dispatch generation is sealed.")
        if request.dispatch_deadline != original.ticket.deadline:
            raise ValueError("An invocation must keep its original dispatch deadline.")
        if original.call_id not in {None, request.call_id}:
            raise ValueError("Dispatch reservation already belongs to another original call.")
        original.call_id = request.call_id

    def invocations(self, run_id: str | None = None) -> tuple[InvocationReference, ...]:
        """Read original retained calls for a subtree or the complete Runtime."""
        with self._owner._lock:
            state = self._owner._state
            if run_id is not None and run_id not in state.runs:
                raise KeyError(run_id)
            return tuple(
                self._reference(call)
                for call in state.invocations.values()
                if _is_descendant(state, call.ticket.run_id, run_id)
            )

    def prepare_invocation(self, request: InvocationRequest) -> InvocationTicket:
        """Reserve original call and resource responsibility before intent submission."""
        _validate_request(request)
        with self._owner._lock:
            existing = self._owner._state.invocations.get(request.call_id)
            if existing is not None:
                if (
                    existing.request != request
                    or existing.request.control_handle is not request.control_handle
                ):
                    raise ValueError("Invocation identity conflicts.")
                return existing.ticket
            if request.device_id is not None and self._owner.is_diagnostic_run(request.run_id):
                raise InvocationAdmissionSealed("Diagnostic execution cannot invoke a device.")
            if request.kind != "verification" and self._invocation_blocked(request):
                raise InvocationAdmissionSealed("Invocation admission is sealed.")
            if request.kind == "verification" and self._verification_sealed(request.run_id):
                raise RuntimeError("Verification authority is sealed.")
            self._require_acceptance_capacity()
            resources = self._owner.resources._usable_resources(
                request.resource_ids, request.run_id
            )
            self._bind_dispatch(request)
            ticket = InvocationTicket(
                request.call_id,
                request.run_id,
                self._owner._generation(request.run_id),
                self._owner._next(),
            )
            self._owner._state.invocations[request.call_id] = _Invocation(ticket, request)
            for resource in resources:
                resource.users.add(ticket.token)
            return ticket

    def device_query_invocations(
        self, run_id: str, *, operation_id: str | None = None
    ) -> tuple[InvocationReference, ...]:
        """Read original binding identities without restoring settled execution duties.

        Each device retains at most two settled references until its next dispatch
        or release. Conflicting originals remain ambiguous rather than replacing
        the first identity. An exact operation lookup also works for a retired
        source Run; its caller must first prove canonical ancestry outside Control.
        These references grant no execution or Stop authority.
        """
        with self._owner._lock:
            state = self._owner._state
            active = (
                self.invocations(run_id)
                if operation_id is None
                else tuple(
                    self._reference(call)
                    for call in state.invocations.values()
                    if (call.request.run_id, call.request.operation_id) == (run_id, operation_id)
                )
            )
            settled = tuple(
                call
                for device in state.devices.values()
                for call in device.query_invocations
                if (
                    _is_descendant(state, call.ticket.run_id, run_id)
                    if operation_id is None
                    else (call.request.run_id, call.request.operation_id) == (run_id, operation_id)
                )
            )
            return active + settled

    def retain_device_query_binding(self, ticket: InvocationTicket) -> None:
        """Keep a dispatched physical identity as its actual invocation is retired.

        The caller still discharges execution and resource duties separately.
        Only the unchanged device owner and dispatch epoch can retain this handle.
        """
        with self._owner._lock:
            call = self._invocation(ticket)
            if not call.dispatched or call.request.device_id is None:
                return
            device = self._owner._state.devices[call.request.device_id]
            if device.dispatch_epoch != call.request.dispatch_epoch or device.run_id != (
                self._owner._run(ticket.run_id).root_id
            ):
                return
            if not any(original.ticket == ticket for original in device.query_invocations):
                device.query_invocations = (*device.query_invocations[:1], self._reference(call))

    def adopt_dispatch_receipt(
        self, ticket: InvocationTicket, *, original_commit_id: str, commit_id: str
    ) -> None:
        """Bind the actual confirmed replacement after the first submission was sealed absent."""
        if commit_id == original_commit_id:
            return
        with self._owner._lock:
            call = self._invocation(ticket)
            if call.dispatched or call.request.intent_commit_id != original_commit_id:
                raise ValueError("Dispatch replacement differs from its original preparation.")
            call.request = replace(call.request, intent_commit_id=commit_id)

    def _dispatch_closed(self, call: _Invocation, *, claim: bool = False) -> bool:
        request = call.request
        if call.dispatched or call.sealed:
            return True
        if request.dispatch_deadline is not None and monotonic() >= request.dispatch_deadline:
            return True
        if request.dispatch_token is not None:
            original = self._owner._state.dispatches.get(request.dispatch_token)
            if (
                original is None
                or original.call_id != request.call_id
                or original.ticket.run_id != request.run_id
            ):
                return True
        if request.delegation_ack:
            # Only the already bound child receipt survives a dispatch generation change.
            state, run_id = self._owner._state, call.ticket.run_id
            return _execution_blocked(state, run_id) and not _diagnostic_scope(state, run_id)
        if request.kind == "verification":
            if self._verification_sealed(call.ticket.run_id) or self._effect_cancelled(request):
                return True
        elif self._invocation_blocked(request):
            return True
        if (
            call.ticket.generation != self._owner._generation(call.ticket.run_id)
            and not self._closing_verification(request)
        ) or not _device_matches(self._owner._state, request):
            return True
        if claim and _unflushed_local_guards(self._owner._state, frozenset({call.ticket.run_id})):
            if request.dispatch_deadline is not None and (
                request.kind == "verification"
                or request.kind == "invoke"
                and request.dispatch_token is not None
            ):
                raise InvocationInputPending("Original Action awaits incoming facts.")
            return True
        return False

    def pending_dispatch(self, ticket: InvocationTicket) -> InvocationReference | None:
        """Stop waiting for writer evidence when this original can no longer dispatch."""
        with self._owner._lock:
            call = self._owner._state.invocations.get(ticket.call_id)
            if call is None or call.ticket != ticket or self._dispatch_closed(call):
                return None
            return self._reference(call)

    def claim_dispatch(
        self, ticket: InvocationTicket, *, commit_id: str, committed_revision: int
    ) -> bool:
        """Claim once after confirmed intent, with permission and in-flight registration."""
        _revision(committed_revision)
        with self._owner._lock:
            if ticket.call_id not in self._owner._state.invocations:
                return False
            call = self._invocation(ticket)
            if commit_id != call.request.intent_commit_id:
                raise ValueError("Dispatch receipt is for another intent.")
            if call.request.kind == "plan" and committed_revision != call.request.source_revision:
                raise ValueError("Computation receipt must confirm its original input revision.")
            if call.intent_revision is not None and call.intent_revision != committed_revision:
                raise ValueError("Original intent receipt revision cannot change.")
            call.intent_revision = committed_revision
            verification = call.request.kind == "verification"
            if self._dispatch_closed(call, claim=True):
                return False
            if call.request.effect_verification and self._owner._scope_closing(ticket.run_id):
                return False
            device = (
                self._owner._state.devices.get(call.request.device_id)
                if call.request.device_id
                else None
            )
            approved = device.recovery_dispatch if device else None
            if call.request.device_id is not None and any(
                other is not call
                and other.dispatched
                and other.request.device_id == call.request.device_id
                and not (
                    approved is not None
                    and approved.operation_id == call.request.operation_id
                    and approved.follows(other)
                )
                and (
                    not other.reporting_only
                    or other.request.dispatch_epoch == call.request.dispatch_epoch
                )
                for other in self._owner._state.invocations.values()
            ):
                return False
            if call.request.dispatch_token is None and not self.has_dispatch_capacity(
                verification=verification
            ):
                return False
            call.dispatched = True
            if call.request.blocks_hook_freeze and self._owner.hooks is not None:
                self._owner.hooks.operation(ticket.run_id, ticket.call_id, stopped=False)
            call.thread_id = get_ident()
            return True

    def wait_for_dispatch_input(
        self, ticket: InvocationTicket, *, commit_id: str | None = None
    ) -> None:
        """Wait for a real fact or cutoff notification within the original caller's budget.

        This releases the same Control lock and never claims a provider on the
        waiting thread. A preparation blocked before storage admission may name the
        preceding commit to wait only for that original. The caller must recheck eligibility.
        """
        with self._owner._input_changed:
            call = self._owner._state.invocations.get(ticket.call_id)
            if call is not None and call.request.dispatch_deadline is not None and not call.sealed:
                # Writer and Inbox state is checked outside Control. Bound this
                # wait even when there is no local native-return guard to wake it.
                remaining = call.request.dispatch_deadline - monotonic()
                if remaining > 0 and not self._dispatch_input_pending(ticket):
                    self._owner._input_changed.wait(min(remaining, 0.02))
            while self._dispatch_input_pending(ticket):
                deadline = self._invocation(ticket).request.dispatch_deadline
                assert deadline is not None
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return
                self._owner._input_changed.wait(remaining)

    def _dispatch_input_pending(self, ticket: InvocationTicket) -> bool:
        call = self._owner._state.invocations.get(ticket.call_id)
        return bool(
            call is not None
            and call.ticket == ticket
            and call.request.dispatch_token in self._owner._state.dispatches
            and not self._dispatch_closed(call)
            and _unflushed_local_guards(self._owner._state, frozenset({ticket.run_id}))
        )

    def _verification_sealed(self, run_id: str) -> bool:
        """The independent safety verification lives until cleanup actually settles."""
        return any(
            self._owner._run(key).cleanup_settled
            for key in _ancestor_ids(self._owner._state, run_id)
        )

    def _invocation_blocked(self, request: InvocationRequest) -> bool:
        if not _execution_blocked(self._owner._state, request.run_id):
            return False
        if (
            request.device_id is not None
            or request.diagnostic_action_id is None
            or request.dispatch_token is None
        ):
            return True
        dispatch = self._owner._state.dispatches.get(request.dispatch_token)
        return not (
            dispatch is not None
            and dispatch.ticket.run_id == request.run_id
            and dispatch.ticket.execution_id == request.diagnostic_action_id
            and _diagnostic_action(self._owner._state, request.run_id, request.diagnostic_action_id)
        )

    def _effect_cancelled(self, request: InvocationRequest) -> bool:
        """The root owns the effect question even when its target child has ended."""
        root = self._owner._run(request.run_id)
        return request.effect_verification and "cancel" in root.cutoff_kinds

    def _closing_verification(self, request: InvocationRequest) -> bool:
        target = request.verification_target_run_id
        state = self._owner._state
        if target is None or target not in state.runs:
            return False
        if state.runs[target].root_id != state.runs[request.run_id].root_id:
            return False
        return self._owner._scope_closing(target) or any(
            state.runs[key].ending_request is not None for key in _ancestor_ids(state, target)
        )

    def _current_recovery_verification(
        self, ticket: InvocationTicket, recovery_generation: int | None
    ) -> bool:
        root = self._owner._run(self._owner._run(ticket.run_id).root_id)
        return (
            recovery_generation is not None
            and recovery_generation <= ticket.generation == root.generation
            and "recovery" in root.cutoff_kinds
            and not self._verification_sealed(ticket.run_id)
        )

    def confirm_verification_result(
        self, run_id: str, operation_id: str, *, effect_answer: bool = False
    ) -> None:
        """Retire Stop eligibility and retain confirmed effect answers through reconciliation."""
        with self._owner._lock:
            if effect_answer and run_id in self._owner._state.runs:
                self._owner._run(run_id).effect_answer_token = self._owner._next()
            for call in self._owner._state.invocations.values():
                if (
                    call.dispatched
                    and call.ticket.run_id == run_id
                    and call.request.operation_id == operation_id
                    and call.request.kind == "verification"
                ):
                    call.verification_result_confirmed = True

    def finish_effect_answers(self, run_id: str, token: int) -> None:
        """Consume only answers visible before the recovery read."""
        with self._owner._lock:
            run = self._owner._state.runs.get(run_id)
            if run is not None and run.effect_answer_token == token:
                run.effect_answer_token = None

    def seal_invocation(
        self,
        ticket: InvocationTicket,
        *,
        recovery_generation: int | None = None,
        verification_finished: bool = False,
    ) -> InvocationReference | None:
        """Close ordinary permission for one original call before requesting its Stop."""
        with self._owner._lock:
            if ticket.call_id not in self._owner._state.invocations:
                return None
            call = self._invocation(ticket)
            if (
                call.request.kind == "verification"
                and not call.sealed
                and not verification_finished
                and not self._effect_cancelled(call.request)
                and (
                    self._closing_verification(call.request)
                    or self._current_recovery_verification(ticket, recovery_generation)
                )
            ):
                return None
            if call.reporting_only or call.verification_result_confirmed:
                return None
            call.sealed = True
            self._owner._input_changed.notify_all()
            return self._reference(call)

    def hold_unclaimed_dispatch(self, ticket: InvocationTicket) -> AcceptanceTicket | None:
        """Keep one input guard for a sealed preparation through registration or retirement."""
        with self._owner._lock:
            if ticket.call_id not in self._owner._state.invocations:
                return None
            call = self._invocation(ticket)
            if call.dispatched:
                return None
            if call.acceptance is not None:
                if call.acceptance.active:
                    return call.acceptance
                # A previously rejected write already released its reserved slot.
                self._require_acceptance_capacity()
            call.sealed = True
            call.acceptance = self._acceptance(ticket.run_id, None)
            self._owner._input_changed.notify_all()
            return call.acceptance

    def discard_prepared(self, ticket: InvocationTicket) -> bool:
        """Retire a proven unclaimed preparation; never retire an admitted call."""
        with self._owner._lock:
            if ticket.call_id not in self._owner._state.invocations:
                return False
            call = self._invocation(ticket)
            if (
                call.dispatched
                or any(
                    lease.invocation.ticket == ticket
                    for lease in self._owner._state.controls.values()
                )
                or (call.acceptance is not None and call.acceptance.active)
            ):
                return False
            self._remove_invocation(call)
            return True

    def wait_invalidated(self, ticket: InvocationTicket, timeout_s: float) -> bool:
        """Wait on the original ticket and control generation without calling a provider."""

        def invalidated() -> bool:
            state = self._owner._state
            call = state.invocations.get(ticket.call_id)
            return (
                call is None
                or call.ticket != ticket
                or call.returned
                or call.sealed
                or self._owner._generation(ticket.run_id) != ticket.generation
                or self._invocation_blocked(call.request)
            )

        with self._owner._input_changed:
            return self._owner._input_changed.wait_for(invalidated, timeout_s)

    def finish_invocation(self, ticket: InvocationTicket) -> AcceptanceTicket:
        """Atomically replace actual in-flight use with original result responsibility.

        Repeated returns reuse the original ticket even after its evidence was
        accepted. Timeouts must not call this method until the real call exits.
        """
        with self._owner._lock:
            previous = self._owner._state.invocation_returns.get(ticket.token)
            if previous is not None:
                return previous
            call = self._invocation(ticket)
            if not call.dispatched:
                raise ValueError("Unclaimed invocation cannot return.")
            if call.acceptance is None:
                call.acceptance = self._acceptance(ticket.run_id, ticket.call_id)
            call.returned = True
            self._owner._input_changed.notify_all()
            if call.request.blocks_hook_freeze and self._owner.hooks is not None:
                self._owner.hooks.operation(ticket.run_id, ticket.call_id, stopped=True)
            call.thread_id = None
            return call.acceptance

    def finish_live_invocation(self, ticket: InvocationTicket) -> AcceptanceTicket | None:
        """Return the actual reference to its current owner under the original control lock."""
        with self._owner._lock:
            result = self._finish_live_invocation_locked(ticket)
        if result is None:
            self._owner.abandoned.close_released_resources()
        return result

    def _finish_live_invocation_locked(self, ticket: InvocationTicket) -> AcceptanceTicket | None:
        if self._owner.abandoned.finish_invocation(ticket):
            return None
        if ticket.run_id not in self._owner._state.runs:
            return None
        return self.finish_invocation(ticket)

    def reserve_exec_guard(self, run_id: str | None) -> AcceptanceTicket:
        """Fence physical claims while an incoming source appends its original."""
        with self._owner._lock:
            self._require_acceptance_capacity()
            return self._acceptance(run_id, None)

    def release_exec_guard(self, ticket: AcceptanceTicket) -> None:
        """Release a local fence after the source has durably handed off or reclaimed input."""
        self._release_guard(ticket)

    def finish_planner_return(
        self, ticket: InvocationTicket
    ) -> tuple[AcceptanceTicket | None, bool]:
        """Publish an actual planner return and detect an ordinary capacity release."""
        with self._owner._lock:
            was_full = not self.has_dispatch_capacity()
            acceptance = self._finish_live_invocation_locked(ticket)
            released = was_full and self.has_dispatch_capacity()
        if acceptance is None:
            self._owner.abandoned.close_released_resources()
        return acceptance, released

    def begin_acceptance(
        self, run_id: str | None, *, call_id: str | None = None
    ) -> AcceptanceTicket:
        """Mark incoming evidence before storage; backpressure leaves source ownership."""
        with self._owner._lock:
            if run_id is not None:
                self._owner._run(run_id)
            if call_id is not None:
                call = self._owner._state.invocations[call_id]
                if call.ticket.run_id != run_id:
                    raise ValueError("Evidence belongs to another Run.")
                if not call.dispatched:
                    raise ValueError("Execution evidence precedes dispatch permission.")
            self._require_acceptance_capacity()
            return self._acceptance(run_id, call_id)

    def wait_for_terminal_input(self, run_id: str, ready: Callable[[str], None]) -> bool:
        """Arm the original ending's one-shot wake only while its fact scope is occupied."""
        with self._owner._lock:
            self._owner._run(run_id)
            blocked = self._terminal_input_scopes()
            if blocked is not None and run_id not in blocked:
                return False
            self._owner._state.terminal_input_waiters[run_id] = ready
            return True

    def _terminal_input_scopes(self) -> set[str] | None:
        """Project the same acceptance/fact-commit scope as terminal reservation under its lock."""
        state = self._owner._state
        if state.unflushed_local_guards:
            return None
        owners = (key for key, run in state.runs.items() if run.unflushed_local_guards)
        blocked: set[str] = set()
        for owner in owners:
            if owner is None:
                return None  # A Runtime-scoped original blocks every ending.
            blocked.update(_ancestor_ids(state, owner))
        return blocked

    def _take_terminal_wakes(self) -> tuple[tuple[str, Callable[[str], None]], ...]:
        waiters = self._owner._state.terminal_input_waiters
        if not waiters:
            return ()
        blocked = self._terminal_input_scopes()
        if blocked is None:
            return ()
        return tuple((key, waiters.pop(key)) for key in tuple(waiters) if key not in blocked)

    def finish_acceptance(
        self,
        ticket: AcceptanceTicket,
        *,
        disposition: AcceptanceDisposition,
        committed_revision: int | None = None,
    ) -> bool:
        """Discharge this evidence and resume an already-confirmed synchronous return.

        Unknown or rejected evidence never creates release proof. An earlier
        confirmed return may settle after its last blocking control exits.
        """
        if disposition not in {"committed", "duplicate", "stale", "rejected", "unknown"}:
            raise ValueError("Unknown acceptance disposition.")
        if committed_revision is not None:
            _revision(committed_revision)
        if disposition == "committed" and committed_revision is None:
            raise ValueError("Committed acceptance requires a revision.")
        return disposition != "unknown" and self._release_guard(ticket)

    def _release_guard(self, ticket: AcceptanceTicket) -> bool:
        with self._owner._lock:
            if ticket.owner != self._owner._nonce or not ticket.active:
                return False
            scope = (
                self._owner._state
                if ticket.run_id is None
                else self._owner._state.runs.get(ticket.run_id)
            )
            if scope is None:
                return False
            scope.unflushed_local_guards -= 1
            ticket.use.active = False
            wakes = self._take_terminal_wakes()
            self._owner._input_changed.notify_all()
        for run_id, notify in wakes:
            notify(run_id)
        return True

    def mark_return_recorded(self, run_id: str, call_id: str) -> None:
        """Retain a software return without Operation evidence until its Run writer drains."""
        with self._owner._lock:
            call = self._owner._state.invocations.get(call_id)
            if (
                call is not None
                and call.ticket.run_id == run_id
                and call.returned
                and call.request.operation_id is None
                and call.request.device_id is None
            ):
                call.return_recorded = True

    def recorded_returns(self, run_id: str) -> tuple[InvocationTicket, ...]:
        with self._owner._lock:
            return tuple(
                call.ticket
                for call in self._owner._state.invocations.values()
                if call.ticket.run_id == run_id and call.return_recorded
            )

    def validate_reporter(self, run_id: str, call_id: str | None) -> None:
        """Validate a bound reporter before its durable Inbox append.

        The caller verifies the issued immutable reporter identity. A settled
        call is not resurrected; a retired Run cannot receive new local evidence.
        """
        with self._owner._lock:
            if run_id not in self._owner._state.runs or self._owner._run(run_id).cleanup_settled:
                raise ResultBindingRetired("Original Run result binding is retired.")
            call = self._owner._state.invocations.get(call_id) if call_id is not None else None
            if call is not None and (call.ticket.run_id != run_id or not call.dispatched):
                raise ValueError("Reporter identity does not match its dispatched original.")

    def begin_report_append(self, run_id: str, call_id: str | None) -> AcceptanceTicket:
        """Order actual callback admission against retirement and physical release."""
        with self._owner._lock:
            self.validate_reporter(run_id, call_id)
            return self.reserve_exec_guard(run_id)

    def settle_invocation(
        self,
        ticket: InvocationTicket,
        *,
        source_revision: int,
        retain_reporter: bool = False,
    ) -> bool:
        """Release actual execution use after current proof, retaining only final report duty.

        A retained reporter owns no query/Stop permission and cannot prevent its
        physical closer from delivering the final source. Final source acceptance
        or the original closer's explicit report drain discharges that same binding.
        """
        _revision(source_revision)
        with self._owner._lock:
            if ticket.call_id not in self._owner._state.invocations:
                return False
            call = self._invocation(ticket)
            if not call.returned or source_revision < (call.intent_revision or 0):
                return False
            if _unflushed_local_guards(self._owner._state, frozenset({ticket.run_id})):
                return False
            if any(t.invocation.ticket == ticket for t in self._owner._state.controls.values()):
                return False
            if retain_reporter:
                if call.reporting_only:
                    return False
                call.reporting_only = True
                call.sealed = True
                for resource_id in call.request.resource_ids:
                    self._owner._state.resources[resource_id].users.discard(call.ticket.token)
            else:
                self.retain_device_query_binding(ticket)
                self._remove_invocation(call)
            return True

    def finish_resource_reports(self, ticket: ResourceCloseTicket) -> tuple[str, ...]:
        """Consume actual provider cutoff plus final-delivery drain for this original closer.

        The physical owner calls this only after Close reports both reporting
        stopped and callbacks drained, including its outstanding final deliveries.
        An active callback/commit still prevents retirement of its own reporter.
        """
        with self._owner._lock:
            resource = self._owner._state.resources[ticket.resource_id]
            if resource.close_ticket != ticket or resource.close_thread_id != get_ident():
                raise ValueError("Reporter handoff requires its actual original resource closer.")
            finished = []
            for call in tuple(self._owner._state.invocations.values()):
                if not call.reporting_only or ticket.resource_id not in call.request.resource_ids:
                    continue
                if _unflushed_local_guards(self._owner._state, frozenset({call.ticket.run_id})):
                    continue
                if any(
                    item.invocation.ticket == call.ticket
                    for item in self._owner._state.controls.values()
                ):
                    continue
                finished.append(call.ticket.run_id)
                self._remove_invocation(call)
            return tuple(dict.fromkeys(finished))

    def stop_claimed(self, control_id: str) -> bool:
        """Skip redundant Stop work for a phase already claimed by its original worker."""
        with self._owner._lock:
            return control_id in self._owner._state.control_claims

    def claim_control(
        self, call_id: str, control_id: str, *, phase_by_return: bool = False
    ) -> ControlLease | None:
        """Claim independent safety capacity for a retained original, even during cutoff."""
        _identity(control_id)
        with ExitStack() as release_workers, self._owner._lock:
            call = self._owner._state.invocations.get(call_id)
            if call is None:
                # A retiring Run can transfer the original Stop to its accepted worker.
                handed = self._owner._state.control_claims.get(control_id)
                if handed is None or handed.invocation.ticket.call_id != call_id:
                    return None
                self._owner.work.detach_call("stop", control_id, release_workers)
                return self._owner._state.control_claims.pop(control_id)
            if call.reporting_only or call.verification_result_confirmed:
                return None
            original = self._reference(call)
            if phase_by_return:
                control_id = original.stop_control_id(phase_by_return=True)
            if control_id in self._owner._state.control_claims:
                return None
            if (
                sum(lease.kind == "stop" for lease in self._owner._state.controls.values())
                >= self._owner._control_limit
            ):
                return None
            if any(
                lease.kind == "stop" and lease.invocation.ticket.call_id == call_id
                for lease in self._owner._state.controls.values()
            ):
                return None
            if any(
                (guard := self._owner._state.control_returns.get(previous.token)) is not None
                and guard.active
                for previous in self._owner._state.control_claims.values()
                if previous.kind == "stop" and previous.invocation.ticket == call.ticket
            ):
                return None
            lease = ControlLease(control_id, original, self._owner._next())
            self._owner._state.controls[control_id] = lease
            self._owner._state.control_threads[lease.token] = get_ident()
            self._owner._state.control_claims[control_id] = lease
            return lease

    def claim_query(self, call_id: str, query_id: str) -> ControlLease | None:
        """Claim one owner query independently of Stop capacity and pending Stop results."""
        _identity(query_id)
        with self._owner._lock:
            call = self._owner._state.invocations.get(call_id)
            if call is None or call.reporting_only:
                return None
            if query_id in self._owner._state.control_claims:
                return None
            if (
                sum(lease.kind == "query" for lease in self._owner._state.controls.values())
                >= self._owner._invocation_limit
            ):
                return None
            if any(
                lease.kind == "query" and lease.invocation.ticket.call_id == call_id
                for lease in self._owner._state.controls.values()
            ):
                return None
            lease = ControlLease(query_id, self._reference(call), self._owner._next(), "query")
            self._owner._state.controls[query_id] = lease
            self._owner._state.control_threads[lease.token] = get_ident()
            self._owner._state.control_claims[query_id] = lease
            return lease

    def finish_live_control(self, lease: ControlLease) -> AcceptanceTicket | None:
        """Return native references or start canonical acceptance under the same lock."""
        with self._owner._lock:
            if not self._owner.abandoned.finish_control(lease):
                return self.finish_control(lease)
        self._owner.abandoned.close_released_resources()
        return None

    def finish_control(self, lease: ControlLease) -> AcceptanceTicket:
        """Record actual safety-call exit and its pending evidence in one operation."""
        with self._owner._lock:
            previous = self._owner._state.control_returns.get(lease.token)
            if previous is not None:
                return previous
            if self._owner._state.controls.get(lease.control_id) != lease:
                raise ValueError("Unknown control lease.")
            ticket = self._acceptance(
                lease.invocation.ticket.run_id, lease.invocation.ticket.call_id
            )
            del self._owner._state.controls[lease.control_id]
            self._owner._state.control_threads.pop(lease.token, None)
            self._owner._state.control_returns[lease.token] = ticket
            self._trim_control_returns()
            return ticket

    def _invocation(self, ticket: InvocationTicket) -> _Invocation:
        call = self._owner._state.invocations[ticket.call_id]
        if call.ticket != ticket:
            raise ValueError("Stale invocation ticket.")
        return call

    def _reference(self, call: _Invocation) -> InvocationReference:
        return InvocationReference(
            call.ticket,
            call.request,
            call.dispatched,
            call.returned,
            call.sealed,
            call.reporting_only,
        )

    def _acceptance(self, run_id: str | None, call_id: str | None) -> AcceptanceTicket:
        scope = self._owner._state if run_id is None else self._owner._run(run_id)
        scope.unflushed_local_guards += 1
        return AcceptanceTicket(run_id, call_id, self._owner._next(), owner=self._owner._nonce)

    def _require_acceptance_capacity(self) -> None:
        state = self._owner._state
        reserved = sum(c.acceptance is None for c in state.invocations.values())
        if (
            _unflushed_local_guards(state, frozenset(state.runs)) + reserved
            >= self._owner._acceptance_limit
        ):
            raise BufferError("Input capacity exhausted; the source retains its original.")

    def _remove_invocation(self, call: _Invocation) -> None:
        # Reporter handoff already released every user. Run-scoped resources may be gone.
        if not call.reporting_only:
            for resource_id in call.request.resource_ids:
                self._owner._state.resources[resource_id].users.discard(call.ticket.token)
        if call.acceptance is not None:
            self._owner._state.invocation_returns[call.ticket.token] = call.acceptance
            self._owner._trim(self._owner._state.invocation_returns)
        finished_controls = tuple(
            key
            for key, lease in self._owner._state.control_claims.items()
            if lease.invocation.ticket == call.ticket
        )
        for key in finished_controls:
            del self._owner._state.control_claims[key]
        if not call.dispatched:
            self._owner.abandoned._forget_dispatch_locked(call.ticket)
        del self._owner._state.invocations[call.ticket.call_id]
        self._owner._input_changed.notify_all()

    def _trim_control_returns(self) -> None:
        for key, ticket in tuple(self._owner._state.control_returns.items()):
            if len(self._owner._state.control_returns) <= self._owner._acceptance_limit:
                return
            if not ticket.active:
                del self._owner._state.control_returns[key]
