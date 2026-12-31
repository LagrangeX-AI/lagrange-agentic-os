"""Original invocation admission and explicit result ownership, without provider I/O locks."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from threading import Timer, get_ident
from time import monotonic
from types import TracebackType
from typing import TYPE_CHECKING, Literal

from lagrange_os.common.bounded_call import current_call_deadline
from lagrange_os.common.errors import StructuredError
from lagrange_os.common.ids import new_global_id
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.time import now, now_iso
from lagrange_os.extensions.interfaces import ExtensionResourceOwner
from lagrange_os.harness.evaluation.contracts import RunAssessment
from lagrange_os.harness.governance.guardrails import GuardrailEscalationRef
from lagrange_os.harness.loop.decision import AgentDecision, DecisionKind
from lagrange_os.harness.loop.planner_call import PlannerCall, bind_planner_call
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
)
from lagrange_os.harness.operations.results import OperationResultReceipt
from lagrange_os.harness.recovery.contracts import RecoveryHumanVerification
from lagrange_os.harness.session.decision_groups import (
    DecisionGroup,
    DecisionResult,
    decision_action_id,
)
from lagrange_os.harness.session.execution_budget import (
    effective_execution_deadline,
    remaining_duration,
)
from lagrange_os.harness.session.facts import (
    ApplyOperationUpdate,
    BindOperation,
    ClaimDispatch,
    DiscardUncalledProposal,
    MarkToolInvocationExited,
    MergeOperation,
    PutGroup,
    RegisterApproval,
    RegisterOperation,
    RetainEvaluationOutput,
    RetainProposalOutput,
    RetireUndispatchedAction,
    RetireUndispatchedOperation,
    RunChange,
    RunChanges,
    RunFactSlice,
    RunReadSet,
    SetActionResult,
    SetEscalations,
    SetRecoveryEvidence,
)
from lagrange_os.harness.session.run import RunResult
from lagrange_os.harness.session.run_state import (
    is_guardrail_approval_operation,
    same_operation_identity,
)
from lagrange_os.harness.session.state_port import (
    RunDispatchPending,
    RunMutationResult,
    RunRevisionConflict,
)
from lagrange_os.harness.session.transitions import RunFactConflict
from lagrange_os.harness.tools.contracts import ToolRequest
from lagrange_os.harness.tools.device_queries import DeviceQueryPort
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control import (
    AcceptanceTicket,
    ControlDecisionUnavailable,
    DispatchTicket,
    InvocationRequest,
    InvocationTicket,
)
from lagrange_os.runtime.control.errors import (
    InvocationAdmissionSealed,
    InvocationInputPending,
)
from lagrange_os.runtime.runs.state.submission import PendingApprovalCommit, PreparedCommit
from lagrange_os.runtime.storage.contracts import ComputationInput, DispatchIntent

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime

_LOGGER = get_structured_logger(__name__)


@dataclass
class InvocationOwner:
    """The actual original provider handle; Control never inspects or invokes it."""

    operation: OperationRef | None
    provider: object | None
    action_id: str | None = None
    receipt: RunMutationResult | None = None
    verification_timer: Timer | None = None
    device_query: DeviceQueryPort | None = None
    pending_approval: PreparedCommit | None = None

    @property
    def is_approval(self) -> bool:
        """Identify the guardrail registration owned by the original Run writer."""
        return self.operation is not None and is_guardrail_approval_operation(self.operation)


@dataclass(frozen=True)
class BoundOperationReporter:
    """Bind asynchronous and explicit control results to one original execution."""

    runtime: AgentRuntime
    operation: OperationRef
    call_id: str
    port: RuntimeInvocationResultPort | None = None

    def validate_identity(self, update: OperationStatusUpdate) -> None:
        """Reject another Run, Operation, kind or dispatch epoch before result acceptance."""
        if (update.run_id, update.operation_id, update.kind, update.dispatch_epoch) != (
            self.operation.run_id,
            self.operation.operation_id,
            self.operation.kind,
            self.operation.dispatch_epoch,
        ):
            raise ValueError("Result reporter cannot accept another original Operation identity.")

    def report(self, update: OperationStatusUpdate) -> OperationResultReceipt:
        """Deliver this execution's result and return only its confirmed acceptance receipt."""
        from lagrange_os.runtime.operations.status_updates import report_operation_status

        self.validate_identity(update)
        receipt = report_operation_status(self.runtime, update, call_id=self.call_id)
        if self.port is not None:
            self.port.record_reported_receipt(receipt)
        return receipt


@dataclass
class RuntimeInvocationResultPort:
    """Retain one actual invocation's return and bind reporters to its original Operation."""

    runtime: AgentRuntime
    ticket: InvocationTicket
    operation: OperationRef | None
    group_id: str | None
    action_index: int | None
    action_kind: DecisionKind | None
    returned: bool = False
    reported_record: OperationRecord | None = None
    skip_redundant_merge: bool = False

    @property
    def call_id(self) -> str:
        """Return the original Control invocation identity."""
        return self.ticket.call_id

    def record_reported_receipt(self, receipt: OperationResultReceipt) -> None:
        """Remember confirmed facts reported synchronously inside the original call."""
        if receipt.record is not None and receipt.disposition in {"applied", "duplicate", "stale"}:
            self.reported_record = receipt.record

    def mark_operation_reported(self, record: OperationRecord) -> None:
        """Record a committed Operation so settle_return skips duplicate MergeOperation."""
        self.reported_record = record
        self.skip_redundant_merge = True

    def reporter(self, operation: OperationRef) -> BoundOperationReporter:
        """Bind result delivery to this invocation; reject changed Operation identity."""
        if self.operation is None or (
            operation.run_id,
            operation.operation_id,
            operation.kind,
            operation.device_id,
            operation.dispatch_epoch,
        ) != (
            self.operation.run_id,
            self.operation.operation_id,
            self.operation.kind,
            self.operation.device_id,
            self.operation.dispatch_epoch,
        ):
            raise ValueError("Reporter requires this invocation's original Operation.")
        return BoundOperationReporter(self.runtime, self.operation, self.call_id, port=self)

    def device_queries(self, request: ToolRequest) -> DeviceQueryPort:
        """Issue a query-only port after the original Tool dispatch was admitted."""
        from lagrange_os.runtime.devices.business_queries import RuntimeDeviceQueryPort

        original = next(
            (
                call
                for call in self.runtime._control.calls.invocations(request.run_id)
                if call.ticket == self.ticket
            ),
            None,
        )
        if original is None or not isinstance(original.request.control_handle, InvocationOwner):
            raise ValueError("Original query invocation is unavailable.")
        owner = original.request.control_handle
        if owner.device_query is None:
            owner.device_query = RuntimeDeviceQueryPort(self, request)
        return owner.device_query

    def _build_return_changes(
        self,
        result: DecisionResult | None,
        record: OperationRecord | None,
    ) -> list[RunChange]:
        changes: list[RunChange] = []
        already_committed = record is not None and (
            self.skip_redundant_merge
            or (self.reported_record is not None and record == self.reported_record)
        )
        if record is not None and self.operation is not None and not already_committed:
            if record.settlement_basis == "local_uncertainty":
                changes.append(
                    ApplyOperationUpdate(
                        OperationStatusUpdate(
                            run_id=record.ref.run_id,
                            operation_id=record.ref.operation_id,
                            kind=record.ref.kind,
                            status="unknown",
                            error=record.error,
                            dispatch_epoch=record.ref.dispatch_epoch,
                            updated_at=record.ref.updated_at,
                        ),
                        mode="local_uncertainty",
                    )
                )
            else:
                changes.append(MergeOperation(record))
        if self.operation is not None and self.operation.kind == "tool":
            changes.append(MarkToolInvocationExited(self.operation))
        if result is not None:
            if (
                self.group_id is None
                or result.decision_index != self.action_index
                or result.kind != self.action_kind
            ):
                raise ValueError("Return changed its original Action identity.")
            changes.append(SetActionResult(self.group_id, result))
        return changes

    def settle_return(
        self,
        result: DecisionResult | None,
        record: OperationRecord | None,
    ) -> tuple[DecisionResult | None, OperationRecord | None]:
        """Retain the actual return once and project its canonical Action and Operation.

        Duplicate returns or changed identity raise. An unconfirmed commit
        keeps the original acceptance responsible until reconciliation.
        """
        from lagrange_os.runtime.operations.status_updates import publish_received_commit

        if self.returned:
            raise RuntimeError("An original invocation returns once.")
        if record is not None and self.operation is not None:
            original = self.operation
            if (record.ref.run_id, record.ref.operation_id, record.ref.kind) != (
                original.run_id,
                original.operation_id,
                original.kind,
            ):
                raise ValueError("Return changed its original Operation identity.")
        elif record is not None:
            raise ValueError("A call without an Operation cannot return Operation evidence.")
        acceptance = self.runtime._control.calls.finish_live_invocation(self.ticket)
        self.returned = True
        if acceptance is None:
            if self.operation is not None and self.operation.device_id:
                self.runtime._device_resources.notify_cleanup_progress(self.operation.device_id)
            return None, None
        changes = self._build_return_changes(result, record)
        mutation = self.runtime._state_port.apply_invocation_return(
            self.ticket.run_id,
            RunChanges(tuple(changes), now_iso()),
            acceptance=acceptance,
            skip_noop=not changes,
        )
        publish_received_commit(self.runtime, mutation)
        accepted = result
        if result is not None:
            group = next(
                (
                    current
                    for _, current in mutation.group_changes
                    if current.group_id == self.group_id
                ),
                None,
            )
            if group is not None:
                accepted = next(
                    (
                        item
                        for item in group.results
                        if item.decision_index == result.decision_index
                    ),
                    result,
                )
        canonical = mutation.operations.get(record.ref.operation_id, record) if record else None
        return accepted, canonical

    def retain_failed_return(self) -> None:
        """Unexpected exits retain uncertainty under the same actual invocation."""
        if self.returned:
            return
        if (
            self.operation is not None
            and self.operation.kind == "delegation"
            and self.group_id is not None
            and self.action_index is not None
        ):
            self.runtime._diagnostics.delegate_stage(
                self.ticket.run_id,
                decision_action_id(self.group_id, self.action_index),
                self.operation.operation_id,
                "invocation_exit",
                "local_uncertainty_requested",
                call_id=self.call_id,
            )
        error = runtime_error(
            "execution.exception", "Original provider invocation exited without a result."
        )
        record = (
            OperationRecord(
                ref=replace(self.operation, status="unknown", updated_at=now_iso()),
                error=error,
                settlement_basis="local_uncertainty",
            )
            if self.operation
            else None
        )
        result = None
        if self.action_index is not None and self.action_kind is not None:
            result = DecisionResult(
                decision_index=self.action_index,
                kind=self.action_kind,
                status="uncertain",
                operation=record.ref if record else None,
                error=error,
                updated_at=now_iso(),
            )
        self.settle_return(result, record)


@dataclass(frozen=True)
class PreparedInvocation:
    """Carry the original dispatch ticket, owner and confirmed request into its actual worker."""

    ticket: InvocationTicket
    owner: InvocationOwner
    receipt: RunMutationResult
    group_id: str | None
    action_index: int | None
    action_kind: DecisionKind | None
    approval: GuardrailEscalationRef | None = None


@contextmanager
def dispatch_scope(runtime: AgentRuntime, run_id: str, execution_id: str) -> Iterator[bool]:
    """Own capacity before Action entry; actual exit resumes existing dirty Run owners."""
    scope_fn = getattr(runtime._state_port, "progression_read_scope", None)
    with scope_fn(run_id) if callable(scope_fn) else nullcontext():
        if runtime._control.is_diagnostic_run(run_id):
            from lagrange_os.runtime.recovery.business import validate_decision

            group_id, index = execution_id.rsplit(":action:", 1)
            group = runtime._state_port.read_group(run_id, group_id)
            if group is None:
                raise ValueError("Diagnostic Action has no original group.")
            validate_decision(runtime, run_id, group.effective_decisions[int(index)])
        if ":action:" in execution_id:
            action_group_id = execution_id.rsplit(":action:", 1)[0]
            initial_reads = RunReadSet(group_ids=(action_group_id,))
            state = runtime._state_port.read_facts(run_id, initial_reads).header
        else:
            state = runtime._state_port.read_facts(run_id).header
        paused_total, _ = runtime._state_port.root_budget(state)
        deadline_at = effective_execution_deadline(state, paused_total)
        run_remaining = remaining_duration(deadline_at, sampled=now())
        remaining = state.controls.call_timeout_s
        if run_remaining is not None:
            remaining = min(remaining, run_remaining)
        deadline = monotonic() + remaining
        inherited = current_call_deadline()
        if inherited is not None:
            deadline = min(deadline, inherited)
        try:
            ticket = runtime._control.calls.reserve_dispatch(
                run_id, execution_id, deadline=deadline
            )
        except InvocationAdmissionSealed:
            yield False
            return
        if ticket is None:
            raise RunDispatchPending("Original Action is waiting for execution capacity.")
        try:
            yield True
        finally:
            if runtime._control.calls.release_dispatch(ticket):
                notify_invocation_return(runtime, run_id)


def _action_dispatch_changes(
    runtime: AgentRuntime,
    run_id: str,
    group_id: str,
    index: int,
    operation: OperationRef | None,
) -> tuple[list[RunChange], int, str | None, str, AgentDecision]:
    facts = runtime._state_port.read_facts(run_id, RunReadSet(group_ids=(group_id,)))
    group = facts.groups[group_id]
    if group is None:
        raise ValueError("Business invocation requires its original group.")
    if index >= len(group.effective_decisions):
        raise ValueError("Business invocation requires its original Action index.")
    if group.dispatch_closed or any(
        result.decision_index == index and result.not_dispatched for result in group.results
    ):
        raise InvocationAdmissionSealed("Original Action admission is closed.")
    if index in group.dispatch_started or any(
        result.decision_index == index
        and (result.operation is None or result.operation.kind != "approval")
        for result in group.results
    ):
        raise RunDispatchPending("Original Action already has dispatch or result evidence.")
    decision = group.effective_decisions[index]
    action_id = decision_action_id(group_id, index)
    if runtime._control.is_diagnostic_run(run_id) or runtime._control.diagnostic_action_permitted(
        run_id, action_id
    ):
        from lagrange_os.runtime.recovery.business import validate_decision

        validate_decision(runtime, run_id, decision)
    changes: list[RunChange] = []
    if not group.governance_approved:
        changes.append(PutGroup(replace(group, governance_approved=True), reviewed=True))
    if facts.header.guardrail_review_escalations:
        changes.append(SetEscalations(()))
    changes.append(ClaimDispatch(group_id, index))
    if operation is not None:
        changes.append(
            BindOperation(operation) if operation.device_id else RegisterOperation(operation)
        )
    return (
        changes,
        facts.revision,
        facts.control.extension_snapshot_id,
        decision_action_id(group_id, index),
        decision,
    )


def _approval_invocation(
    intent: DispatchIntent,
    owner: InvocationOwner,
    dispatch: DispatchTicket,
    resources: tuple[str, ...],
    commit_id: str,
) -> InvocationRequest:
    """Bind the original approval to its enclosing handler's capacity and deadline."""
    assert intent.operation_id is not None
    return InvocationRequest(
        intent.call_id,
        dispatch.run_id,
        intent.operation_id,
        intent.activation_id,
        commit_id,
        "invoke",
        owner,
        source_revision=intent.source_revision,
        operation_id=intent.operation_id,
        resource_ids=resources,
        dispatch_token=dispatch.token,
        dispatch_deadline=dispatch.deadline,
    )


def _prepare_approval(
    runtime: AgentRuntime,
    approval: RegisterApproval,
    request: Mapping[str, object],
    provider: object | None,
    resources: tuple[str, ...],
) -> PreparedInvocation:
    """Serialize registration with peer replies. The caller retains the actual provider call."""
    operation, association = approval.operation, approval.association
    run_id = operation.run_id
    port, calls = runtime._state_port, runtime._control.calls
    dispatch = calls.find_dispatch(run_id, f"approval:{association.request_id}")
    if dispatch is None or dispatch.generation != approval.group.control_generation:
        raise InvocationAdmissionSealed("Original approval reservation is unavailable.")
    owner = InvocationOwner(operation, provider)
    changes = RunChanges((approval,), now_iso())
    call_id, first_commit = new_global_id("call"), new_global_id("commit")
    ticket: InvocationTicket | None = None

    @contextmanager
    def reservation(facts: RunFactSlice) -> Iterator[tuple[DispatchIntent, str]]:
        nonlocal ticket
        activation = facts.control.extension_snapshot_id
        if activation is None or dispatch.deadline is None or monotonic() >= dispatch.deadline:
            raise InvocationAdmissionSealed("Original approval reservation is no longer valid.")
        intent = DispatchIntent(
            call_id,
            None,
            activation,
            dispatch.generation,
            facts.revision,
            request,
            operation_id=operation.operation_id,
            purpose="guardrail_approval",
        )
        if ticket is None:
            commit_id = first_commit
            ticket = calls.prepare_invocation(
                _approval_invocation(intent, owner, dispatch, resources, commit_id)
            )
        else:
            original = calls.pending_dispatch(ticket)
            if original is None or original.request.activation_id != activation:
                raise InvocationAdmissionSealed("Original approval preparation was revoked.")
            commit_id = new_global_id("commit")
        try:
            yield intent, commit_id
        except PendingApprovalCommit as error:
            _defer_approval_registration(runtime, ticket, owner, error.candidate)
            raise

    try:
        delay = 0.05
        while (receipt := port.register_approval_once(run_id, changes, reservation)) is None:
            assert ticket is not None
            delay = _wait_for_approval_retry(runtime, ticket, dispatch, delay)
        assert ticket is not None and receipt.commit_id is not None
        calls.adopt_dispatch_receipt(
            ticket, original_commit_id=first_commit, commit_id=receipt.commit_id
        )
        owner.receipt = receipt
        return PreparedInvocation(ticket, owner, receipt, None, None, None, association)
    except RunFactConflict as error:
        if error.code == "runtime.approval.admission_closed":
            raise InvocationAdmissionSealed(str(error)) from error
        raise
    finally:
        if ticket is not None and owner.receipt is None and owner.pending_approval is None:
            calls.discard_prepared(ticket)


def _wait_for_approval_retry(
    runtime: AgentRuntime, ticket: InvocationTicket, dispatch: DispatchTicket, delay: float
) -> float:
    """Back off on the original caller so peer answers can use the Run writer."""
    assert dispatch.deadline is not None
    remaining = dispatch.deadline - monotonic()
    if (
        runtime._control.calls.wait_invalidated(ticket, min(delay, remaining))
        or monotonic() >= dispatch.deadline
    ):
        raise InvocationAdmissionSealed("Original approval reservation is no longer valid.")
    return min(2.0, delay * 2)


def _defer_approval_registration(
    runtime: AgentRuntime,
    ticket: InvocationTicket,
    owner: InvocationOwner,
    candidate: PreparedCommit,
) -> None:
    """Seal the original before handing its unresolved commit to the receipt wake."""
    guard = runtime._control.calls.hold_unclaimed_dispatch(ticket)
    assert guard is not None
    # Registration must not release the guard. Only retirement closes this invocation.
    owner.pending_approval = candidate
    _schedule_approval_settlement(runtime, ticket, owner)


def _fail_unregistered_approval(
    runtime: AgentRuntime, ticket: InvocationTicket, guard: AcceptanceTicket
) -> None:
    """Close admission before releasing the guard so governance cannot renew the deadline."""
    from lagrange_os.runtime.runs.cleanup import request_run_cleanup

    reason = "Original approval registration did not commit before admission closed."
    error = runtime_error("runtime.approval.not_dispatched", reason)
    request_run_cleanup(
        runtime,
        ticket.run_id,
        candidate=RunResult(ticket.run_id, "failed", error=error),
        reason=reason,
        expected_generation=ticket.generation,
    )
    runtime._control.calls.finish_acceptance(guard, disposition="rejected")


def prepare_execution(
    runtime: AgentRuntime,
    run_id: str,
    execution: str | RegisterApproval,
    operation: OperationRef | None = None,
    group_id: str | None = None,
    *,
    request: Mapping[str, object] | None = None,
    control_handle: object | None = None,
    verification: RecoveryHumanVerification | None = None,
) -> PreparedInvocation:
    """Record the original Action, approval or effect verification before its worker claims it."""
    resources = tuple(
        dict.fromkeys(
            (
                *_scope_resources(runtime, run_id, verification=verification is not None),
                *getattr(control_handle, "resource_ids", ()),
            )
        )
    )
    if isinstance(execution, RegisterApproval):
        if request is None or execution.operation.run_id != run_id:
            raise ValueError("Approval requires its original operation and request.")
        return _prepare_approval(runtime, execution, request, control_handle, resources)
    control = runtime._control.snapshot(run_id)
    action_id = None
    index = None
    kind = None
    dispatch = None
    dispatch_deadline = None
    if verification is None:
        if group_id is None:
            raise ValueError("Business invocation requires its original group.")
        index = operation.decision_index if operation else _action_index(execution, group_id)
        if index is None:
            raise ValueError("Business invocation requires its original Action index.")
        changes, source_revision, activation, action_id, decision = _action_dispatch_changes(
            runtime, run_id, group_id, index, operation
        )
        kind = decision.kind
        effective: Mapping[str, object] = {
            "parameters": decision.payload_mapping(),
            "timeout_s": decision.timeout_s,
        }
        dispatch = runtime._control.calls.find_dispatch(run_id, action_id)
        if dispatch is None:
            raise InvocationAdmissionSealed("Original Action handler has exited.")
        dispatch_deadline = dispatch.deadline
    else:
        if (
            request is None
            or operation is None
            or verification.operation_id != operation.operation_id
            or verification.kind != "effect_verification"
        ):
            raise ValueError("Verification dispatch changed its original association.")
        effective = request
        prep_facts = runtime._state_port.read_facts(run_id)
        source_revision = prep_facts.control.state_revision
        activation = prep_facts.control.extension_snapshot_id
        changes = [RegisterOperation(operation)]
        verifications = prep_facts.header.recovery_verifications
        if not any(item.request_id == verification.request_id for item in verifications):
            changes.append(
                SetRecoveryEvidence(
                    prep_facts.header.recovery_anomalies, (*verifications, verification)
                )
            )
        if verification.deadline_at is not None:
            remaining = remaining_duration(verification.deadline_at, sampled=now())
            assert remaining is not None
            dispatch_deadline = monotonic() + remaining
    call_id = new_global_id("call")
    commit_id = new_global_id("commit")
    if activation is None:
        raise ValueError("Invocation requires its original extension activation.")
    intent = DispatchIntent(
        call_id,
        action_id,
        activation,
        control.generation,
        source_revision,
        effective,
        operation_id=operation.operation_id if operation else None,
        device_id=operation.device_id if operation else None,
        dispatch_epoch=operation.dispatch_epoch if operation else None,
        purpose="effect_verification" if verification is not None else "action",
    )
    delegate = operation if kind == "delegate" else None
    owner = InvocationOwner(operation, control_handle, action_id)
    invocation = InvocationRequest(
        call_id,
        run_id,
        execution,
        activation,
        commit_id,
        "verification" if verification is not None else "invoke",
        owner,
        source_revision=source_revision,
        operation_id=intent.operation_id,
        device_id=intent.device_id,
        dispatch_epoch=intent.dispatch_epoch,
        resource_ids=resources,
        blocks_hook_freeze=kind in {"tool_call", "device_action"} and operation is None,
        dispatch_token=dispatch.token if dispatch is not None else None,
        dispatch_deadline=dispatch_deadline,
        verification_target_run_id=verification.target.run_id if verification else None,
        effect_verification=verification is not None,
        delegation_ack=delegate is not None and delegate.kind == "delegation",
        diagnostic_action_id=action_id
        if action_id is not None
        and (runtime._control.diagnostic_action_permitted(run_id, action_id))
        else None,
    )
    ticket, mutation = _submit_preparation(runtime, invocation, intent, tuple(changes), delegate)
    owner.receipt = mutation
    return PreparedInvocation(ticket, owner, mutation, group_id, index, kind)


def _submit_preparation(
    runtime: AgentRuntime,
    invocation: InvocationRequest,
    intent: DispatchIntent,
    changes: tuple[RunChange, ...],
    delegate: OperationRef | None,
) -> tuple[InvocationTicket, RunMutationResult]:
    """Keep the original delegate retry owner when its unsubmitted version changes."""
    has_claim = any(isinstance(change, ClaimDispatch) for change in changes)
    while True:
        ticket = runtime._control.calls.prepare_invocation(invocation)
        receipt = _submit_intent(
            runtime, ticket, invocation, intent, changes, delegate, has_claim=has_claim
        )
        if receipt is not None:
            assert receipt.commit_id is not None
            runtime._control.calls.adopt_dispatch_receipt(
                ticket, original_commit_id=invocation.intent_commit_id, commit_id=receipt.commit_id
            )
            return ticket, receipt
        assert delegate is not None
        revision = _current_delegate_revision(
            runtime, invocation, intent, delegate, has_claim=has_claim
        )
        intent = replace(intent, source_revision=revision)
        invocation = replace(
            invocation, source_revision=revision, intent_commit_id=new_global_id("commit")
        )


def _submit_intent(
    runtime: AgentRuntime,
    ticket: InvocationTicket,
    invocation: InvocationRequest,
    intent: DispatchIntent,
    changes: tuple[RunChange, ...],
    delegate: OperationRef | None,
    *,
    has_claim: bool = False,
) -> RunMutationResult | None:
    """Discard a stale delegate ticket only with proof its candidate could never commit."""
    calls = runtime._control.calls
    try:
        return runtime._state_port.apply_dispatch(
            ticket.run_id,
            RunChanges(changes, now_iso()),
            intent=intent,
            commit_id=invocation.intent_commit_id,
            expected_revision=intent.source_revision,
        )
    except RunRevisionConflict:
        if delegate is None and (not has_claim or invocation.device_id is not None):
            if intent.purpose == "effect_verification":
                calls.discard_prepared(ticket)
            else:
                retire_undispatched(runtime, ticket)
            raise
        if not calls.discard_prepared(ticket):
            raise
        if delegate is None:
            raise
    except BaseException:
        calls.discard_prepared(ticket)
        raise
    return None


def _current_delegate_revision(
    runtime: AgentRuntime,
    invocation: InvocationRequest,
    intent: DispatchIntent,
    delegate: OperationRef,
    *,
    has_claim: bool = False,
) -> int:
    group_id, index = delegate.decision_group_id, delegate.decision_index
    assert group_id is not None and index is not None
    facts = runtime._state_port.read_facts(invocation.run_id, RunReadSet(group_ids=(group_id,)))
    group = facts.groups[group_id]
    claim_valid = (
        (index not in group.dispatch_started)
        if (group is not None and has_claim)
        else (group is not None and group.governance_approved and index in group.dispatch_started)
    )
    if (
        invocation.dispatch_deadline is None
        or monotonic() >= invocation.dispatch_deadline
        or facts.control.extension_snapshot_id != intent.activation_id
        or group is None
        or group.dispatch_closed
        or not claim_valid
        or group.control_generation != intent.control_generation
        or any(
            result.decision_index == index
            and (result.operation is None or result.operation.kind != "approval")
            for result in group.results
        )
    ):
        raise InvocationAdmissionSealed("Original delegate preparation is no longer authorized.")
    # apply_dispatch validates the unchanged governed payload and Operation at this revision.
    return facts.revision


def execution_scope(
    runtime: AgentRuntime,
    run_id: str,
    execution: str | RegisterApproval,
    operation: OperationRef | None = None,
    group_id: str | None = None,
    *,
    request: Mapping[str, object] | None = None,
    control_handle: object | None = None,
) -> _ExecutionScope:
    """Prepare the original request, then yield its claimed result port or None if fenced.

    Exiting the actual call retains any missing return and notifies its owner;
    unresolved execution and storage responsibilities remain with Control.
    """
    return _ExecutionScope(
        runtime,
        partial(
            prepare_execution,
            runtime,
            run_id,
            execution,
            operation,
            group_id,
            request=request,
            control_handle=control_handle,
        ),
    )


class _ExecutionScope:
    """Keep one preparation while synchronous or asynchronous callers await its original facts."""

    def __init__(self, runtime: AgentRuntime, prepare: Callable[[], PreparedInvocation]) -> None:
        self.runtime = runtime
        self.prepare = prepare
        self.entered: AbstractContextManager[RuntimeInvocationResultPort | None] | None = None

    def __enter__(self) -> RuntimeInvocationResultPort | None:
        try:
            prepared = self.prepare()
        except InvocationAdmissionSealed:
            self.entered = nullcontext(None)
            return self.entered.__enter__()
        self.entered = entered_execution(self.runtime, prepared)
        return self.entered.__enter__()

    async def __aenter__(self) -> RuntimeInvocationResultPort | None:
        try:
            prepared = self.prepare()
        except InvocationAdmissionSealed:
            self.entered = nullcontext(None)
            return self.entered.__enter__()
        try:
            while True:
                try:
                    claimed = _claim_execution(self.runtime, prepared)
                    break
                except InvocationInputPending:
                    await asyncio.to_thread(
                        self.runtime._control.calls.wait_for_dispatch_input, prepared.ticket
                    )
        except BaseException:
            _seal_failed_claim(self.runtime, prepared)
            raise
        self.entered = _claimed_execution(self.runtime, prepared, claimed)
        return self.entered.__enter__()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        assert self.entered is not None
        return self.entered.__exit__(exc_type, exc, traceback)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        return self.__exit__(exc_type, exc, traceback)


def _seal_failed_claim(runtime: AgentRuntime, prepared: PreparedInvocation) -> None:
    """Keep settlement with the original owner when a read or wait was interrupted."""
    runtime._control.calls.seal_invocation(prepared.ticket)
    if prepared.approval is not None:
        notify_invocation_return(runtime, prepared.ticket.run_id)


def _approval_pending(runtime: AgentRuntime, prepared: PreparedInvocation, revision: int) -> bool:
    approval = prepared.approval
    operation = prepared.owner.operation
    assert approval is not None and operation is not None
    facts = runtime._state_port.consume_last_physical_facts(
        prepared.ticket.run_id, expected_revision=revision
    )
    if facts is None or approval not in facts.header.guardrail_review_escalations:
        return False
    current = facts.operations[approval.operation_id]
    return (
        current is not None
        and current.ref.status == "pending"
        and same_operation_identity(current.ref, operation)
    )


def _claim_execution(runtime: AgentRuntime, prepared: PreparedInvocation) -> bool:
    assert prepared.receipt.commit_id is not None
    run_id = prepared.ticket.run_id
    native = runtime._control.calls.pending_dispatch(prepared.ticket)
    if native is None:
        return False
    claim = partial(
        runtime._control.calls.claim_dispatch,
        prepared.ticket,
        commit_id=prepared.receipt.commit_id,
        committed_revision=prepared.receipt.after_revision,
    )
    if native.request.delegation_ack:
        # The committed Outbox owns child intake. This call only echoes that child's identity.
        return claim()
    port = runtime._state_port
    scopes = (
        (runtime.runtime_instance_id, run_id) if native.request.device_id is not None else (run_id,)
    )
    approval = prepared.approval
    evidence = (
        port.physical_evidence(scopes, operation_ids=(approval.operation_id,))
        if approval is not None
        else port.physical_evidence(scopes)
    )
    if evidence is not None:
        proof, revisions = evidence
        latest = dict(revisions)[run_id]
        if latest < prepared.receipt.after_revision:
            return False
        if (
            native.request.dispatch_token is None
            and native.request.kind not in {"plan", "verification"}
            and latest != prepared.receipt.after_revision
        ):
            return False
        operation = prepared.owner.operation
        if approval is not None:
            if not _approval_pending(runtime, prepared, latest):
                return False
        elif operation is not None and latest != prepared.receipt.after_revision:
            facts = port.read_facts(
                run_id,
                RunReadSet(operation_ids=(operation.operation_id,)),
                expected_revision=latest,
            )
            current = facts.operations[operation.operation_id]
            if (
                current is None
                or current.ref.kind != operation.kind
                or current.ref.dispatch_epoch != operation.dispatch_epoch
                or current.ref.status != "pending"
            ):
                return False
            if native.request.kind == "verification" and not any(
                item.operation_id == operation.operation_id
                for item in facts.header.recovery_verifications
            ):
                return False
        claimed = port._writer.use_idle_proof(proof, claim)
        if claimed is not None:
            return claimed
    expiry = native.request.dispatch_deadline
    if expiry is not None and monotonic() < expiry:
        raise InvocationInputPending("Original dispatch awaits its canonical Run Inbox and writer.")
    return False


@contextmanager
def entered_execution(
    runtime: AgentRuntime, prepared: PreparedInvocation
) -> Iterator[RuntimeInvocationResultPort | None]:
    """Claim only in the actual worker; queued preparations retain their original owner."""
    try:
        while True:
            try:
                claimed = _claim_execution(runtime, prepared)
                break
            except InvocationInputPending:
                runtime._control.calls.wait_for_dispatch_input(prepared.ticket)
    except BaseException:
        if prepared.approval is not None:
            _seal_failed_claim(runtime, prepared)
        raise
    with _claimed_execution(runtime, prepared, claimed) as port:
        yield port


@contextmanager
def _claimed_execution(
    runtime: AgentRuntime, prepared: PreparedInvocation, claimed: bool
) -> Iterator[RuntimeInvocationResultPort | None]:
    """Retain actual provider lifetime only after its original claim has completed."""
    ticket = prepared.ticket
    operation = prepared.owner.operation
    if not claimed:
        if not retire_undispatched(runtime, ticket) and prepared.approval is not None:
            notify_invocation_return(runtime, ticket.run_id)
        yield None
        return
    port = RuntimeInvocationResultPort(
        runtime, ticket, operation, prepared.group_id, prepared.action_index, prepared.action_kind
    )
    try:
        yield port
    finally:
        try:
            port.retain_failed_return()
        finally:
            notify_invocation_return(runtime, ticket.run_id)


def retire_undispatched(
    runtime: AgentRuntime, ticket: InvocationTicket, *, defer_approval: bool = False
) -> bool:
    """Retire an unclaimed preparation, leaving background approval work to its Run writer."""
    original = runtime._control.calls.seal_invocation(ticket, verification_finished=True)
    if original is None:
        return True
    if original.dispatched:
        return False
    owner = original.request.control_handle
    if not isinstance(owner, InvocationOwner):
        return False
    operation = owner.operation
    if owner.is_approval:
        return _retire_unclaimed_approval(runtime, ticket, owner, defer=defer_approval)
    if not runtime._state_port._writer.idle((ticket.run_id,)):
        return False
    if operation is not None:
        if operation.kind == "delegation":
            return runtime._control.calls.discard_prepared(ticket)
        record = runtime._state_port.read_operation(ticket.run_id, operation.operation_id)
        if record is not None and record.settlement_basis == "local_not_dispatched":
            return runtime._control.calls.discard_prepared(ticket)
        if record is not None:
            return _commit_undispatched(
                runtime,
                ticket,
                RetireUndispatchedOperation(operation, retire_action=owner.action_id is not None),
            )
    if owner.action_id is None:
        return runtime._control.calls.discard_prepared(ticket)
    group_id, _, raw_index = owner.action_id.rpartition(":action:")
    return _commit_undispatched(runtime, ticket, RetireUndispatchedAction(group_id, int(raw_index)))


def _retire_unclaimed_approval(
    runtime: AgentRuntime, ticket: InvocationTicket, owner: InvocationOwner, *, defer: bool
) -> bool:
    """Only the original caller waits for settlement of a confirmed registration."""
    if owner.receipt is None and owner.pending_approval is None:
        return False  # The original writer still owns the registration.
    if runtime._control.abandoned.dispatch_recheck_scheduled(ticket):
        return False
    return _submit_approval_settlement(
        runtime, ticket, owner, wait=not defer and owner.receipt is not None
    )


def _schedule_approval_settlement(
    runtime: AgentRuntime, ticket: InvocationTicket, owner: InvocationOwner
) -> None:
    """Wake the message pump only when the original ticket first needs a retry."""

    def submit() -> None:
        _submit_approval_settlement(runtime, ticket, owner)

    if runtime._control.abandoned.retain_dispatch_recheck(ticket, submit):
        runtime._run_message_pump.notify()


def _submit_approval_settlement(
    runtime: AgentRuntime, ticket: InvocationTicket, owner: InvocationOwner, *, wait: bool = False
) -> bool:
    """Share the Run writer's settlement between the original caller and background workers."""
    writer = runtime._state_port._writer
    settle = partial(_settle_approval, runtime, ticket, owner)
    try:
        future = runtime._control.abandoned.submit_write(
            ticket.run_id,
            ticket.call_id,
            partial(writer.submit, ticket.run_id, settle, notify_idle=False),
            partial(notify_invocation_return, runtime, ticket.run_id),
        )
    except BufferError:
        # A different Run may own all slots. Its writer exit need not wake this Run.
        _schedule_approval_settlement(runtime, ticket, owner)
        return False
    return wait and future is not None and not writer.owns(ticket.run_id) and future.result()


def _settle_approval(
    runtime: AgentRuntime, ticket: InvocationTicket, owner: InvocationOwner
) -> bool:
    """Settle after registration on the same writer, without retiring the reviewed Action."""
    from lagrange_os.runtime.operations.status_updates import publish_received_commit

    calls, port = runtime._control.calls, runtime._state_port
    guard = calls.hold_unclaimed_dispatch(ticket)
    if guard is None:
        return False
    pending = owner.pending_approval
    if pending is not None:
        result = port.resolve_pending_approval(pending, guard)
        if result == "unknown":
            return False
        owner.pending_approval = None
        if owner.receipt is None:
            if result == "not_committed":
                _fail_unregistered_approval(runtime, ticket, guard)
                return calls.discard_prepared(ticket)
            owner.receipt = result
        elif isinstance(result, RunMutationResult):
            publish_received_commit(runtime, result)
            return calls.discard_prepared(ticket)

    operation = owner.operation
    assert operation is not None
    change = RetireUndispatchedOperation(operation, retire_action=False)
    try:
        mutation = port.retire_approval_once(ticket.run_id, RunChanges((change,), now_iso()), guard)
    except PendingApprovalCommit as error:
        owner.pending_approval = error.candidate
        mutation = None
    if mutation is None:
        _schedule_approval_settlement(runtime, ticket, owner)
        return False
    publish_received_commit(runtime, mutation)
    return calls.discard_prepared(ticket)


def _commit_undispatched(
    runtime: AgentRuntime, ticket: InvocationTicket, change: RunChange
) -> bool:
    from lagrange_os.runtime.operations.status_updates import publish_received_commit

    acceptance = runtime._control.calls.begin_acceptance(ticket.run_id)
    mutation = runtime._state_port.apply_invocation_return(
        ticket.run_id, RunChanges((change,), now_iso()), acceptance=acceptance
    )
    publish_received_commit(runtime, mutation)
    return runtime._control.calls.discard_prepared(ticket)


def _action_index(execution_id: str, group_id: str) -> int:
    prefix = f"{group_id}:action:"
    if not execution_id.startswith(prefix) or not execution_id[len(prefix) :].isdecimal():
        raise ValueError("Synchronous invocation requires its canonical Action identity.")
    return int(execution_id[len(prefix) :])


def notify_invocation_return(
    runtime: AgentRuntime, run_id: str, *, runtime_resource_released: bool = False
) -> None:
    """Notify every independent owner without replacing the actual return's receipt."""
    from lagrange_os.runtime.runs.cleanup import resume_run_cleanup
    from lagrange_os.runtime.runs.work_notifications import input_settled

    notifications: tuple[Callable[[], object], ...] = ()
    if runtime._control.find_snapshot(run_id) is not None:
        notifications = (
            lambda: runtime._recovery.submit(runtime._root_id_for_run(run_id)),
            lambda: resume_run_cleanup(runtime, run_id),
            lambda: input_settled(runtime, None),
        )
    if runtime_resource_released:
        notifications += (lambda: resume_run_cleanup(runtime, runtime.runtime_instance_id),)
    for notify in notifications:
        try:
            notify()
        except Exception as error:
            try:
                _LOGGER.error(
                    "Actual invocation exit notification remains pending.",
                    extra=structured_log_extra(
                        run_id=run_id,
                        error_type=type(error).__name__,
                    ),
                )
            except Exception:
                continue  # Diagnostics cannot veto the actual return or later notifications.


@contextmanager
def planning_scope(runtime: AgentRuntime, run_id: str) -> Iterator[tuple[str, int, bool]]:
    """Expose current authority; an original commit wait does not reject an admitted Action."""
    yield runtime._control.planning_scope_state(run_id)


def _scope_resources(
    runtime: AgentRuntime, run_id: str, *, verification: bool = False
) -> tuple[str, ...]:
    """Borrow injected Run, ancestor and Runtime extension resources for the actual call."""
    ids = list(
        runtime._extension_resources.resource_ids(
            ExtensionResourceOwner("runtime", runtime._control.runtime_id)
        )
    )
    if verification:
        owner = ExtensionResourceOwner("run", run_id)
        for extension_id in runtime._scene_profile.active_extension_ids.get("human_task", ()):
            ids.extend(runtime._extension_resources.resource_ids(owner, extension_id))
        return tuple(dict.fromkeys(ids))
    current: str | None = run_id
    while current is not None:
        ids.extend(
            runtime._extension_resources.resource_ids(ExtensionResourceOwner("run", current))
        )
        current = runtime._control.parent_run_id(current)
    return tuple(dict.fromkeys(ids))


@contextmanager
def resource_scope(runtime: AgentRuntime, run_id: str) -> Iterator[bool]:
    """Track actual reader/provider resource use; this confers no dispatch permission."""
    ids = _scope_resources(runtime, run_id)
    use = runtime._control.resources.acquire_software_resources(ids, run_id=run_id)
    try:
        yield True
    finally:
        runtime._control.resources.release_resources(use)
        notify_invocation_return(runtime, run_id)


@contextmanager
def observation_scope(runtime: AgentRuntime, run_id: str) -> Iterator[bool]:
    """Read current observation eligibility without granting a lasting execution lease."""
    snapshot = runtime._control.snapshot(run_id)
    yield not (snapshot.closing or snapshot.terminal or snapshot.recovery_blocked)


def reject_waiting_reentry(runtime: AgentRuntime) -> None:
    """Raise RuntimeContractError when a Runtime owner would wait for its own exit."""
    if runtime._control.is_owned_thread(get_ident()):
        raise RuntimeContractError(
            "runtime.lifecycle.reentrant_wait",
            "Waiting lifecycle calls cannot run inside a Runtime owner.",
        )


@dataclass
class RuntimeComputationResultPort:
    """Retain one actual model return under its immutable input and original Control ticket."""

    runtime: AgentRuntime
    ticket: InvocationTicket
    kind: Literal["planner", "evaluator"]
    input_id: str
    input_revision: int
    returned: bool = False
    _deferred_acceptance: AcceptanceTicket | None = None
    _retained: bool = False

    def _retain(self, change: RetainProposalOutput | RetainEvaluationOutput) -> None:
        from lagrange_os.runtime.operations.status_updates import publish_received_commit

        if self.returned:
            raise RuntimeError("An original computation returns once.")
        acceptance = self.runtime._control.calls.finish_live_invocation(self.ticket)
        self.returned = True
        self._retained = True
        if acceptance is None:
            return
        receipt = self.runtime._state_port.apply_invocation_return(
            self.ticket.run_id,
            RunChanges((change,), now_iso()),
            acceptance=acceptance,
        )
        publish_received_commit(self.runtime, receipt)

    def mark_proposal_deferred(self) -> None:
        """Defer planner commit to caller admission without opening an acceptance ticket yet."""
        if self.kind != "planner":
            raise ValueError("Only the original planner can return its candidate.")
        if self.returned:
            raise RuntimeError("An original computation returns once.")
        self.returned = True

    def finish_proposal_return(self) -> AcceptanceTicket:
        """Finish this planner ticket so caller admission can coalesce RetainProposalOutput."""
        if self.kind != "planner":
            raise ValueError("Only the original planner can return its candidate.")
        if self._deferred_acceptance is not None:
            return self._deferred_acceptance
        acceptance, capacity_released = self.runtime._control.calls.finish_planner_return(
            self.ticket
        )
        if acceptance is None:
            self.returned = True
            self._retained = True
            raise ControlDecisionUnavailable("The original planner's Run has retired.")
        self.returned = True
        self._deferred_acceptance = acceptance
        if capacity_released:
            # The planner borrowed a Runtime-wide slot. Dirty waiters can belong
            # to another branch; their existing Control gates still decide admission.
            self.runtime._state_port._notify_input_settled(None)
        return acceptance

    def retain_deferred_proposal(
        self, candidate_output: Mapping[str, object] | None, error: StructuredError | None = None
    ) -> None:
        """Persist candidate output under the planner ticket on fallback or pre-commit failure."""
        from lagrange_os.runtime.operations.status_updates import publish_received_commit

        if self._retained:
            return
        acceptance = self.finish_proposal_return()
        self._deferred_acceptance = None
        self._retained = True
        receipt = self.runtime._state_port.apply_invocation_return(
            self.ticket.run_id,
            RunChanges(
                (
                    RetainProposalOutput(
                        self.input_id, self.input_revision, candidate_output, error
                    ),
                ),
                now_iso(),
            ),
            acceptance=acceptance,
        )
        publish_received_commit(self.runtime, receipt)

    def discard_deferred_proposal(self) -> None:
        """Reject an unused coalesced handoff ticket without leaving Control open."""
        if self._retained:
            return
        acceptance = self.finish_proposal_return()
        self._deferred_acceptance = None
        if self.runtime._control.calls.finish_acceptance(acceptance, disposition="rejected"):
            self.runtime._state_port._notify_input_settled(acceptance.run_id)
        _settle_unpublished_return(self.runtime, self.ticket)

    def retain_proposal(
        self, candidate_output: Mapping[str, object] | None, error: StructuredError | None = None
    ) -> None:
        """Retain this actual planner return against its immutable input identity."""
        if self.kind != "planner":
            raise ValueError("Only the original planner can return its candidate.")
        self._retain(
            RetainProposalOutput(self.input_id, self.input_revision, candidate_output, error)
        )

    def retain_assessment(self, assessment: RunAssessment) -> None:
        """Retain this evaluator's actual return without granting terminal qualification."""
        if self.kind != "evaluator" or assessment.evaluation_id != self.input_id:
            raise ValueError("Evaluator return changed its original input.")
        self._retain(RetainEvaluationOutput(assessment))


def _computation_authority(
    runtime: AgentRuntime,
    run_id: str,
    original: ComputationInput,
    receipt: RunMutationResult | None,
) -> tuple[int, str, DecisionGroup | None]:
    """Read fixed input authority and activation in at most one bounded fact query."""
    if original.kind == "planner" and receipt is not None:
        committed = next(
            (item for _, item in receipt.proposal_changes if item.iteration_id == original.call_id),
            None,
        )
        activation = receipt.after.extension_snapshot_id
        if committed is not None and activation is not None:
            if committed.input_revision != original.source_revision:
                raise ValueError("Computation input lost its original proposal identity.")
            committed_gen = committed.control_generation
            if type(committed_gen) is not int or committed_gen < 0:
                raise ValueError("Computation input requires its original control generation.")
            return committed_gen, activation, None
    reads = (
        RunReadSet(proposal_ids=(original.call_id,))
        if original.kind == "planner"
        else RunReadSet(group_ids=(original.call_id,))
    )
    facts = runtime._state_port.read_facts(run_id, reads)
    activation = facts.control.extension_snapshot_id
    if activation is None:
        raise ValueError("Computation requires its actual extension activation.")
    generation: object
    if original.kind == "planner":
        record = facts.proposals[original.call_id]
        if record is None or record.input_revision != original.source_revision:
            raise ValueError("Computation input lost its original proposal identity.")
        generation = record.control_generation
        group = None
    else:
        generation = original.actual_input.get("control_generation")
        group = facts.groups[original.call_id]
        if group is None:
            raise ValueError("Evaluation requires its original finish group.")
    if type(generation) is not int or generation < 0:
        raise ValueError("Computation input requires its original control generation.")
    return generation, activation, group


@contextmanager
def computation_scope(
    runtime: AgentRuntime,
    run_id: str,
    kind: Literal["planner", "evaluator"],
    call_id: str,
    receipt: RunMutationResult | None,
) -> Iterator[RuntimeComputationResultPort | None]:
    """Claim original committed input, including an evaluator waiting for capacity.

    A fresh call supplies its input receipt. Evaluator continuation can instead
    read the same committed original; both paths recheck its original generation
    and the currently confirmed revision before any provider enters.
    """
    if receipt is None and kind != "evaluator":
        raise ValueError("A planner requires its original input receipt.")
    if receipt is not None and (
        receipt.run_id != run_id or (kind, call_id) not in receipt.computation_input_ids
    ):
        raise ValueError("Computation requires a confirmed input receipt.")
    original = runtime._state_port.read_computation_input(run_id, kind, call_id)
    if receipt is not None and (receipt.commit_id, receipt.after_revision) != (
        original.commit_id,
        original.committed_revision,
    ):
        raise ValueError("Computation receipt differs from its original input submission.")
    generation, activation, group = _computation_authority(runtime, run_id, original, receipt)
    invocation_id = f"computation:{run_id}:{kind}:{call_id}"
    if kind == "evaluator":
        assert group is not None
        if group.evaluation.get("completion") is not None or any(
            item.ticket.call_id == invocation_id and item.dispatched
            for item in runtime._control.calls.invocations(run_id)
        ):
            runtime._dispatcher._submit_followup(run_id)
            yield None
            return
    try:
        ticket = runtime._control.calls.prepare_invocation(
            InvocationRequest(
                invocation_id,
                run_id,
                call_id,
                activation,
                original.commit_id,
                "plan",
                InvocationOwner(None, None),
                source_revision=original.committed_revision,
                resource_ids=_scope_resources(runtime, run_id),
            )
        )
    except InvocationAdmissionSealed:
        ticket = None
    if (
        ticket is None
        or ticket.generation != generation
        or not _claim_computation(runtime, ticket, original)
    ):
        if ticket is not None:
            runtime._control.calls.discard_prepared(ticket)
        if kind == "planner":
            # No provider result exists. Retain this control fact through the same
            # acceptance owner so a competing/unknown commit cannot lose it.
            discarded = runtime._control.calls.begin_acceptance(run_id)
            runtime._state_port.apply_invocation_return(
                run_id,
                RunChanges(
                    (DiscardUncalledProposal(call_id, original.source_revision),), now_iso()
                ),
                acceptance=discarded,
            )
        else:
            # Coalesce behind the existing progression. Actual call/commit exit
            # wakes this waiter; a refused claim is not an evaluator failure.
            runtime._dispatcher._submit_followup(run_id)
        yield None
        return
    port = RuntimeComputationResultPort(runtime, ticket, kind, call_id, original.source_revision)
    try:
        deadline = current_call_deadline()
        if kind == "planner" and deadline is not None:
            call = PlannerCall(
                ticket.call_id,
                ticket.generation,
                deadline,
                partial(runtime._control.calls.wait_invalidated, ticket),
            )
            with bind_planner_call(call):
                yield port
        else:
            yield port
    finally:
        try:
            if not port.returned:
                if kind == "planner":
                    port.retain_proposal(
                        None,
                        runtime_error(
                            "agent_loop.exception", "Planner exited without its actual result."
                        ),
                    )
                else:
                    # Evaluation runner must turn provider exceptions into the original assessment.
                    acceptance = runtime._control.calls.finish_live_invocation(ticket)
                    if acceptance is not None:
                        runtime._control.calls.finish_acceptance(acceptance, disposition="rejected")
                        _settle_unpublished_return(runtime, ticket)
        finally:
            notify_invocation_return(runtime, run_id)


def _claim_computation(
    runtime: AgentRuntime, ticket: InvocationTicket, original: ComputationInput
) -> bool:
    port = runtime._state_port
    evidence = port.physical_evidence((ticket.run_id,))
    if evidence is None:
        return False
    proof, revisions = evidence
    observed_revision = dict(revisions)[ticket.run_id]
    observed = port.consume_last_physical_facts(ticket.run_id, expected_revision=observed_revision)
    current = observed.control if observed is not None else port.read_control(ticket.run_id)
    input_revision = (
        original.source_revision
        if original.kind == "planner"
        else original.actual_input.get("input_revision")
    )
    if (
        current.state_revision != observed_revision
        or current.state_revision < original.committed_revision
        or current.planning_input_revision != input_revision
    ):
        return False
    return (
        port._writer.use_idle_proof(
            proof,
            partial(
                runtime._control.calls.claim_dispatch,
                ticket,
                commit_id=original.commit_id,
                committed_revision=original.committed_revision,
            ),
        )
        is True
    )


def _settle_unpublished_return(runtime: AgentRuntime, ticket: InvocationTicket) -> None:
    """Release only an actual exited computation under current Run authority."""
    port = runtime._state_port
    runtime._control.calls.mark_return_recorded(ticket.run_id, ticket.call_id)
    evidence = port.physical_evidence((ticket.run_id,))
    if evidence is None:
        return
    proof, revisions = evidence
    port._writer.use_idle_proof(
        proof,
        partial(
            runtime._control.calls.settle_invocation,
            ticket,
            source_revision=dict(revisions)[ticket.run_id],
        ),
    )


def bind_device_operation(runtime: AgentRuntime, operation: OperationRef) -> None:
    """Validate the already committed original binding; never create a second registration."""
    original = next(
        (
            item
            for item in runtime._control.calls.invocations(operation.run_id)
            if item.dispatched
            and not item.returned
            and (item.request.operation_id, item.request.device_id, item.request.dispatch_epoch)
            == (
                operation.operation_id,
                operation.device_id,
                operation.dispatch_epoch,
            )
        ),
        None,
    )
    if original is None:
        raise RuntimeContractError(
            "runtime.operation.unclaimed", "Physical request has no original dispatched owner."
        )
    record = runtime._state_port.read_operation(operation.run_id, operation.operation_id)
    if record is None or (record.ref.device_id, record.ref.dispatch_epoch, record.ref.kind) != (
        operation.device_id,
        operation.dispatch_epoch,
        operation.kind,
    ):
        raise RuntimeContractError(
            "runtime.operation.binding_conflict", "Original physical binding is not canonical."
        )
