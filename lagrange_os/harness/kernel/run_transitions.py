"""Translate Harness stage outcomes into persisted Kernel run transitions."""

from __future__ import annotations

from dataclasses import replace
from itertools import chain
from typing import Protocol

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.harness.kernel.decision_group_runner import DecisionGroupRunResult
from lagrange_os.harness.kernel.evaluation import EvaluationResult
from lagrange_os.harness.kernel.types import (
    GuardrailOutcome,
    KernelResult,
)
from lagrange_os.harness.loop.payloads import DeviceActionPayload
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import requested_failure_response
from lagrange_os.harness.session.facts import ConfirmLoopFeedback, RunChanges, SetRunOutcome
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunResult
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.session.state_port import (
    RunMutationResult,
    RunRevisionConflict,
    RunStatePort,
    RunStateSnapshot,
    SnapshotCapture,
)


class _RunTransitionServices(Protocol):
    @property
    def state_port(self) -> RunStatePort: ...

    @property
    def diagnostics(self) -> RuntimeDiagnostics: ...


def apply_active_state(
    services: _RunTransitionServices,
    run_id: str,
    changes: RunChanges,
    *,
    expected_revision: int | None = None,
) -> RunMutationResult:
    """Fence active-state admission against the exact revision read by the caller."""
    for attempt in range(3):
        current = services.state_port.read_control(run_id)
        revision = current.state_revision if expected_revision is None else expected_revision
        effective = (
            changes
            if current.status not in TERMINAL_RUN_STATUSES
            else RunChanges((), changes.occurred_at)
        )
        try:
            return services.state_port.apply(run_id, effective, expected_revision=revision)
        except RunRevisionConflict:
            if expected_revision is not None or attempt == 2:
                raise
    raise AssertionError("Unreachable active-state retry exit.")


def capture_active_state(
    services: _RunTransitionServices,
    run_id: str,
    changes: RunChanges,
    *,
    expected_revision: int | None = None,
    recent_history_limit: int | None = None,
) -> SnapshotCapture:
    """Commit finite active-state intents and capture their exact confirmed revision."""
    for attempt in range(3):
        current = services.state_port.read_control(run_id)
        revision = current.state_revision if expected_revision is None else expected_revision
        effective = (
            changes
            if current.status not in TERMINAL_RUN_STATUSES
            else RunChanges((), changes.occurred_at)
        )
        try:
            _, capture = services.state_port.apply_and_capture(
                run_id,
                effective,
                expected_revision=revision,
                recent_history_limit=(
                    recent_history_limit if current.status not in TERMINAL_RUN_STATUSES else None
                ),
            )
            return capture
        except RunRevisionConflict:
            if expected_revision is not None or attempt == 2:
                raise
    raise AssertionError("Unreachable active capture retry exit.")


def _blocked_recovery_error(state: RunState, error: StructuredError) -> StructuredError:
    """Keep the original failure and the error that prevented its sole recovery action."""
    group = state.latest_decision_group
    if group is None or len(group.effective_decisions) != 1 or len(group.results) != 1:
        return error
    result = group.results[0]
    payload = group.effective_decisions[0].payload
    if (
        not result.not_dispatched
        or result.error != error
        or not isinstance(payload, DeviceActionPayload)
        or not payload.recovery_of
        or payload.recovery_cause is None
        or error.details.get("operation_id", payload.recovery_of) != payload.recovery_of
        or error.details.get("recovery_of", payload.recovery_of) != payload.recovery_of
    ):
        return error
    for record in chain(
        state.pending_operation_records, reversed(state.terminal_operation_records)
    ):
        if (
            record.ref.operation_id == payload.recovery_of
            and record.ref.run_id == state.run_id
            and record.ref.device_id == payload.device_id
            and requested_failure_response(record) == payload.capability
        ):
            return replace(
                payload.recovery_cause,
                details={
                    **payload.recovery_cause.details,
                    "recovery_of": payload.recovery_of,
                    "recovery_error": to_json_dict(error),
                },
            )
    return error


def failed_kernel_result(
    *,
    state: RunState,
    services: _RunTransitionServices | None,
    error: StructuredError,
    stage: str,
    reason: str,
    governance_valid: bool,
) -> KernelResult:
    """Build an intended failed result; Runtime owns terminal side effects."""

    if services is not None:
        state = services.state_port.load(state.run_id).state
    if stage == "guardrail":
        error = _blocked_recovery_error(state, error)
    failed = replace(state, status="failed", last_error=error)
    return KernelResult.build(
        state=failed,
        status="failed",
        output=KernelResult.output(
            task_success=False,
            governance_valid=governance_valid,
            stage=stage,
            reason=reason,
            error=error,
        ),
        error=error,
    )


def waiting_kernel_result(
    services: _RunTransitionServices,
    state: RunState,
    reason: str,
    *,
    pending_feedback: list[ConfirmLoopFeedback] | None = None,
) -> KernelResult:
    """Capture the waiting outcome and any already delivered feedback in one revision."""
    output = KernelResult.output(
        task_success=False,
        governance_valid=True,
        stage="evaluation",
        reason=reason,
    )
    provisional = RunResult(run_id=state.run_id, status="waiting", output=output)
    # Only callbacks that returned successfully have a deferred receipt. If the
    # capture fails or a terminal transition wins, the caller still owns the flush.
    receipt = max(pending_feedback, key=lambda item: item.revision) if pending_feedback else None
    outcome = SetRunOutcome("waiting", provisional)
    snapshot = capture_active_state(
        services,
        state.run_id,
        RunChanges((outcome, receipt) if receipt else (outcome,), now_iso()),
        recent_history_limit=state.controls.recent_history_limit,
    ).materialize()
    waiting = snapshot.state
    if pending_feedback and receipt and waiting.loop_feedback_revision >= receipt.revision:
        pending_feedback.clear()
    services.diagnostics.emit(state.run_id, "run_waiting", {"reason": reason})
    if snapshot.result is not None and snapshot.result.status == "waiting":
        return KernelResult(state=waiting, result=snapshot.result)
    return KernelResult.build(state=waiting, status="waiting", output=output)


def kernel_result_from_evaluation(
    *,
    evaluated: EvaluationResult,
    state: RunState,
    services: _RunTransitionServices,
) -> KernelResult | None:
    """Translate an evaluation disposition into run progression."""

    if evaluated.status == "continue":
        return None
    if evaluated.status == "waiting":
        return waiting_kernel_result(services, state, evaluated.reason or "evaluation_waiting")
    if evaluated.status == "succeeded":
        return _succeeded_kernel_result(evaluated=evaluated, state=state)
    if evaluated.status == "failed":
        error = evaluated.error or runtime_error(
            "evaluation.failed",
            "Evaluation failed.",
        )
        return failed_kernel_result(
            state=state,
            services=services,
            error=error,
            stage="evaluation",
            reason=evaluated.reason or "failed",
            governance_valid=True,
        )
    error = runtime_error(
        "evaluation.unsupported_status",
        f"Unsupported evaluation status: {evaluated.status}",
    )
    return failed_kernel_result(
        state=state,
        services=services,
        error=error,
        stage="evaluation",
        reason="evaluation_failed",
        governance_valid=True,
    )


def _succeeded_kernel_result(*, evaluated: EvaluationResult, state: RunState) -> KernelResult:
    """Carry the accepted assessment itself; Runtime checks it against current facts."""
    assessment = evaluated.assessment
    if assessment is None:
        raise ValueError("Success requires an accepted outcome assessment.")
    succeeded = replace(
        state,
        status="succeeded",
        latest_assessment=assessment,
        evaluation_input=assessment.evaluation_input,
    )
    return KernelResult.build(
        state=succeeded,
        status="succeeded",
        output=KernelResult.success_output(
            evaluated.output,
            reason=evaluated.reason or "succeeded",
        ),
    )


def kernel_result_from_guardrail(
    *,
    guarded: GuardrailOutcome,
    state: RunState,
    services: _RunTransitionServices,
) -> KernelResult | None:
    """Translate a Guardrail disposition into run progression."""

    if guarded.status == "allowed":
        return None
    if guarded.status == "escalation_required":
        return _escalation_kernel_result(guarded, state, services)
    if guarded.status == "denied":
        error = guarded.error or runtime_error(
            "policy.denied",
            "Guardrail denied execution without a StructuredError.",
        )
        return failed_kernel_result(
            state=state,
            services=services,
            error=error,
            stage="guardrail",
            reason="policy_denied",
            governance_valid=True,
        )
    error = runtime_error(
        "guardrail.unsupported_status",
        f"Unsupported guardrail status: {guarded.status}",
    )
    return failed_kernel_result(
        state=state,
        services=services,
        error=error,
        stage="guardrail",
        reason="guardrail_failed",
        governance_valid=False,
    )


def _escalation_kernel_result(
    guarded: GuardrailOutcome, state: RunState, services: _RunTransitionServices
) -> KernelResult:
    """Enter waiting without restoring approval associations retired by recovery."""
    if guarded.group is None:
        error = runtime_error(
            "guardrail.missing_group",
            "GuardrailEngine requested escalation without a DecisionGroup.",
        )
        return failed_kernel_result(
            state=state,
            services=services,
            error=error,
            stage="guardrail",
            reason="guardrail_failed",
            governance_valid=False,
        )
    snapshot = services.state_port.capture(
        state.run_id, recent_history_limit=state.controls.recent_history_limit
    ).materialize()
    return approval_waiting_result(snapshot)


def approval_waiting_result(snapshot: RunStateSnapshot) -> KernelResult:
    """Leave the wait and its pending IDs for one revision-bound Runtime commit."""
    waiting = replace(snapshot.state, status="waiting")
    return KernelResult.build(
        state=waiting,
        status="waiting",
        approval_wait_revision=snapshot.state_revision,
        output=KernelResult.output(
            task_success=False,
            governance_valid=True,
            stage="guardrail",
            reason="escalation_required",
            pending_operations=waiting.pending_operations,
        ),
    )


def kernel_result_from_group_run(
    *,
    group_result: DecisionGroupRunResult,
    state: RunState,
    services: _RunTransitionServices,
) -> KernelResult | None:
    """Translate DecisionGroup dispatch into waiting or continued progression."""

    for result in group_result.group.results:
        if result.kind == "select_entity" and result.status == "uncertain":
            return failed_kernel_result(
                state=state,
                services=services,
                error=result.error
                or runtime_error("entity_selection.uncertain", "Entity claim is unconfirmed."),
                stage="execution",
                reason="entity_selection_uncertain",
                governance_valid=True,
            )
    if not group_result.waiting:
        return None
    with services.diagnostics.stage(state.run_id, "execution.wait_state"):
        control = services.state_port.read_control(state.run_id)
    services.diagnostics.emit(state.run_id, "run_waiting", {"reason": "operation_started"})
    if control.status not in TERMINAL_RUN_STATUSES:
        return None
    snapshot = services.state_port.load(state.run_id)
    assert snapshot.result is not None
    return KernelResult(state=snapshot.state, result=snapshot.result)
