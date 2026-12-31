"""Resume approval from current local facts before any governed re-dispatch."""

from concurrent.futures import TimeoutError
from dataclasses import replace

from lagrange_os.common.bounded_call import bounded_call
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.time import now_iso
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.kernel.governance.escalation import (
    EscalationResolution,
    approval_denied_error,
)
from lagrange_os.harness.kernel.governance.escalation import (
    escalation_status as current_escalation_status,
)
from lagrange_os.harness.kernel.run_services import RunLoopServices
from lagrange_os.harness.kernel.run_transitions import (
    apply_active_state,
    approval_waiting_result,
    capture_active_state,
    failed_kernel_result,
)
from lagrange_os.harness.kernel.types import GuardrailOutcome, KernelResult
from lagrange_os.harness.session.facts import (
    RetireUnissuedDecisions,
    RunChanges,
    RunReadSet,
)
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.session.state_port import (
    RunStatePort,
    SnapshotCapture,
)


def resume_guardrail_review(
    *,
    services: RunLoopServices,
    context: AgentContext,
    state: RunState,
) -> GuardrailOutcome | KernelResult | None:
    """Recheck authority and approval evidence atomically, then project outside locks."""
    group = state.latest_decision_group
    if group is None:
        error = runtime_error(
            "guardrail.missing_decision_group",
            "Guardrail review resume requested without a DecisionGroup.",
        )
        return failed_kernel_result(
            services=services,
            state=state,
            error=error,
            stage="guardrail",
            reason="guardrail_failed",
            governance_valid=False,
        )
    observed = services.guardrails.review_escalation_status(
        group=group,
        escalations=state.guardrail_review_escalations,
        state=state,
    )
    resolution: EscalationResolution = "waiting"
    latest_state = state

    with services.planning_scope() as control:
        current = services.state_port.read_control(state.run_id)
        invalidated = not control[2] or control[:2] != (group.root_run_id, group.control_generation)
        if not invalidated:
            latest_state, resolution = _current_approval_state(
                services.state_port, state, group.group_id
            )
        if invalidated or resolution == "denied":
            error = (
                runtime_error(
                    "runtime.control_invalidated",
                    "Approval review belongs to an obsolete control generation.",
                )
                if invalidated
                else approval_denied_error(
                    group.group_id,
                    latest_state.guardrail_review_escalations,
                    latest_state.terminal_operation_records,
                )
            )
            changes = RunChanges((RetireUnissuedDecisions((group.group_id,), error),), now_iso())
        else:
            changes = RunChanges((), now_iso())
        if observed == "waiting" or resolution == "waiting" or invalidated:
            capture = capture_active_state(
                services,
                state.run_id,
                changes,
                expected_revision=current.state_revision,
                recent_history_limit=current.controls.recent_history_limit,
            )
        else:
            if changes.changes:
                apply_active_state(
                    services,
                    state.run_id,
                    changes,
                    expected_revision=current.state_revision,
                )
            capture = None
    if invalidated or resolution == "denied":
        services.notify_record_delivery(state.run_id)
    if invalidated:
        assert capture is not None
        retired = capture.materialize().state
        return KernelResult.build(
            state=replace(retired, status="waiting"),
            status="waiting",
            output={"stage": "guardrail", "reason": "control_invalidated"},
        )
    if resolution == "denied":
        return failed_kernel_result(
            services=services,
            state=latest_state,
            error=error,
            stage="guardrail",
            reason="policy_denied",
            governance_valid=True,
        )
    return _approval_result(services, context, latest_state, resolution, capture)


def _approval_result(
    services: RunLoopServices,
    context: AgentContext,
    state: RunState,
    resolution: EscalationResolution,
    capture: SnapshotCapture | None,
) -> GuardrailOutcome | KernelResult | None:
    """Project the confirmed approval disposition outside control."""
    if resolution == "waiting":
        return approval_waiting_result(capture.materialize()) if capture is not None else None
    latest_group = state.latest_decision_group
    if latest_group is None:
        return None

    def resume() -> GuardrailOutcome:
        with services.guardrails.components.resource_scope() as permitted:
            if not permitted:
                return GuardrailOutcome(
                    status="denied",
                    error=runtime_error(
                        "runtime.control_invalidated", "Approval resume authority was revoked."
                    ),
                )
            return services.guardrails.resume_group(
                group=latest_group,
                approved=state.guardrail_review_escalations,
                context=context,
            )

    try:
        return bounded_call(resume, state.controls.call_timeout_s, name="lagrange-approval")
    except TimeoutError:
        return failed_kernel_result(
            services=services,
            state=state,
            error=runtime_error("guardrail.call_timeout", "Approval resume budget exhausted."),
            stage="guardrail",
            reason="guardrail_timeout",
            governance_valid=False,
        )


def _current_approval_state(
    state_port: RunStatePort,
    state: RunState,
    group_id: str,
) -> tuple[RunState, EscalationResolution]:
    """Read one group's approval associations and only their canonical Operations."""
    facts = state_port.read_facts(state.run_id, RunReadSet(group_ids=(group_id,)))
    group = facts.groups[group_id]
    escalations = facts.header.guardrail_review_escalations
    op_ids = tuple(dict.fromkeys(escalation.operation_id for escalation in escalations))
    if op_ids:
        op_facts = state_port.read_facts(
            state.run_id, RunReadSet(operation_ids=op_ids), expected_revision=facts.revision
        )
        records = tuple(
            record
            for escalation in escalations
            if (record := op_facts.operations[escalation.operation_id]) is not None
        )
    else:
        records = ()
    latest = replace(
        state,
        decision_groups=(group,) if group is not None else (),
        guardrail_review_escalations=escalations,
        pending_operation_records=tuple(
            record for record in records if record.ref.status == "pending"
        ),
        terminal_operation_records=tuple(
            record for record in records if record.ref.status != "pending"
        ),
    )
    resolution: EscalationResolution = next(
        (
            status
            for escalation in escalations
            if (
                status := current_escalation_status(
                    escalation=escalation, group_id=group_id, state=latest
                )
            )
            != "resolved"
        ),
        "resolved",
    )
    return latest, resolution
