"""Model invocation, atomic proposal admission and post-admission governance."""

from collections.abc import Mapping
from concurrent.futures import TimeoutError
from dataclasses import replace
from threading import Lock
from time import monotonic

from lagrange_os.common.bounded_call import bounded_call, current_call_deadline
from lagrange_os.common.errors import StructuredError
from lagrange_os.common.evidence_limits import (
    MAX_CANDIDATE_OUTPUT_BYTES,
    EvidenceLimitError,
    evidence_size,
)
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.serialization import Unset, from_json_dict, to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.harness.context.actual_input import (
    freeze_agent_context,
    freeze_agent_context_with_evidence,
)
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.hooks.contracts import HookYield
from lagrange_os.harness.kernel.components import HarnessComponents
from lagrange_os.harness.kernel.decision_group_runner import unissued_decision_indexes
from lagrange_os.harness.kernel.governance.admission import (
    is_short_query,
    validate_decision_group_admission,
)
from lagrange_os.harness.kernel.governance.approval_resume import resume_guardrail_review
from lagrange_os.harness.kernel.governance.failure import governance_failure
from lagrange_os.harness.kernel.proposal_admission import ProposalAdmissionFacts, admit_proposal
from lagrange_os.harness.kernel.proposal_feedback import deliver_loop_feedback
from lagrange_os.harness.kernel.run_services import RunLoopServices
from lagrange_os.harness.kernel.run_transitions import apply_active_state, failed_kernel_result
from lagrange_os.harness.kernel.types import GuardrailOutcome, KernelResult
from lagrange_os.harness.loop.interfaces import AgentLoopProposal
from lagrange_os.harness.loop.payloads import ToolCallPayload, WaitPayload
from lagrange_os.harness.loop.plan import RunPlan
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.observability.proposals import (
    publish_proposal_disposition,
)
from lagrange_os.harness.session.decision_groups import decision_action_id
from lagrange_os.harness.session.facts import (
    ConfirmLoopFeedback,
    PutProposal,
    RetireUnissuedDecisions,
    RunChange,
    RunChanges,
    RunReadSet,
    SetIteration,
    SetPlanning,
    SetWake,
)
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.session.state_port import (
    RunEvidencePending,
    RunMutationResult,
    RunRevisionConflict,
)

_LOGGER = get_structured_logger(__name__)


def resume_returned_proposal(
    *,
    services: RunLoopServices,
    components: HarnessComponents,
    state: RunState,
    iteration_index: int,
) -> tuple[GuardrailOutcome | KernelResult | None, RunState, AgentContext] | None:
    """Complete the latest original return before allocating another planning input."""
    if iteration_index == 0:
        return None
    record = services.state_port.read_proposal(state.run_id, f"iteration_{iteration_index}")
    if (
        record is None
        or record.status != "planning"
        or (record.candidate_output is None and record.error is None)
    ):
        return None
    if record.actual_input is None or record.control_generation is None:
        raise ValueError("Returned proposal lost its original input authority.")
    context = freeze_agent_context(from_json_dict(record.actual_input, AgentContext))
    if (context.run_id, context.iteration_id, context.planning_input_revision) != (
        state.run_id,
        record.iteration_id,
        record.input_revision,
    ):
        raise ValueError("Returned proposal differs from its original input.")
    state = replace(state, iteration_index=iteration_index)
    return _call_and_finalize(
        services,
        components,
        context,
        state,
        record,
        (context.root_run_id, record.control_generation),
        None,
    )


def finalize_ended_proposal(components: HarnessComponents, run_id: str) -> str | None:
    """Finalize retained model facts and return the terminal Run's last iteration."""
    current = components.state_port.read_control(run_id)
    if current.status not in TERMINAL_RUN_STATUSES or current.iteration_index == 0:
        return None
    iteration_id = f"iteration_{current.iteration_index}"
    record = components.state_port.read_proposal(run_id, iteration_id)
    if (
        record is None
        or record.status != "planning"
        or (record.candidate_output is None and record.error is None)
    ):
        return iteration_id
    receipt = components.state_port.apply(
        run_id,
        RunChanges(
            (
                PutProposal(
                    replace(
                        record,
                        status="failed" if record.error is not None else "discarded",
                        reason_code="model_failed"
                        if record.error is not None
                        else "control_invalidated",
                    )
                ),
            ),
            now_iso(),
        ),
        expected_revision=current.state_revision,
    )
    if receipt.changed:
        _finalize_proposal_disposition(components, run_id, record.iteration_id, preserve_error=True)
    return iteration_id


def resume_admitted_group(
    *,
    services: RunLoopServices,
    state: RunState,
    control_identity: tuple[str, int],
) -> tuple[GuardrailOutcome | KernelResult | None, RunState, AgentContext] | None:
    """Finish the latest accepted obligation before funding another model call."""
    facts = services.state_port.read_facts(state.run_id, RunReadSet(include_latest_group=True))
    group = facts.groups[facts.latest_group_id] if facts.latest_group_id is not None else None
    if group is None or group.dispatch_closed or not unissued_decision_indexes(group):
        return None
    group, disposition = services.state_port.read_latest_group_with_proposal(state.run_id)
    if group is None or group.dispatch_closed or not unissued_decision_indexes(group):
        return None
    if disposition is None or disposition.status != "accepted" or disposition.actual_input is None:
        raise ValueError(
            "An unissued admitted group requires its original accepted proposal input."
        )
    if (
        disposition.group_id != group.group_id
        or disposition.iteration_id != group.iteration_id
        or disposition.decisions != group.decisions
        or disposition.action_ids
        != tuple(decision_action_id(group.group_id, index) for index in range(len(group.decisions)))
    ):
        raise ValueError("Admitted group differs from its original proposal.")
    context = from_json_dict(disposition.actual_input, AgentContext)
    if disposition.accepted_plan_update is not None:
        plan = disposition.accepted_plan_update["plan"]
        if plan is not None and not isinstance(plan, Mapping):
            raise ValueError("Accepted plan update must contain an object or null.")
        context = replace(
            context, active_plan=None if plan is None else from_json_dict(plan, RunPlan)
        )
    context = freeze_agent_context(context)
    if (
        context.run_id != state.run_id
        or context.iteration_id != disposition.iteration_id
        or context.planning_input_revision != disposition.input_revision
    ):
        raise ValueError("Admitted group input has a different original identity.")
    escalations = facts.header.guardrail_review_escalations
    state = replace(state, decision_groups=(group,), guardrail_review_escalations=escalations)
    if (group.root_run_id, group.control_generation) != control_identity:
        _retire_governance_group(
            services,
            context,
            disposition,
            runtime_error(
                "runtime.control_invalidated",
                "Original admitted group authority expired.",
            ),
        )
        return None, state, context
    if escalations:
        return (
            resume_guardrail_review(services=services, context=context, state=state),
            state,
            context,
        )
    if group.governance_approved:
        # Capacity or pending inputs may defer even the first Action. Completed
        # governance fixes its effective parameters independently of dispatch.
        return GuardrailOutcome(status="allowed", group=group), state, context
    return _review_group_with_budget(
        services,
        context,
        state,
        AgentLoopProposal(group.decisions),
        disposition,
        control_identity,
    )


def propose_and_review_next_group(
    *,
    services: RunLoopServices,
    components: HarnessComponents,
    context: AgentContext,
    state: RunState,
    control_identity: tuple[str, int],
    pending_feedback: list[ConfirmLoopFeedback] | None = None,
) -> tuple[GuardrailOutcome | KernelResult | None, RunState, AgentContext]:
    """Reserve the call budget and fix immutable input before dispatch or effects."""
    if not components.prepare_execution_reports():
        return (
            KernelResult.build(
                state=replace(state, status="waiting"),
                status="waiting",
                output={"reason": "execution_report_backpressure", "task_success": False},
            ),
            state,
            context,
        )
    try:
        context, actual_input = freeze_agent_context_with_evidence(context)
    except (TypeError, ValueError):
        return (
            failed_kernel_result(
                services=services,
                state=state,
                error=runtime_error(
                    "runtime.context.invalid_input",
                    "The actual decision input cannot be retained within the contract limits.",
                ),
                stage="context",
                reason="invalid_actual_input",
                governance_valid=True,
            ),
            state,
            context,
        )
    if components.checkpoint_gate is not None:
        gated = components.checkpoint_gate.checkpoint(
            "before_planning", context, control_identity[1], ()
        )
        if gated is not context:
            context, actual_input = freeze_agent_context_with_evidence(gated)
    record = ProposalRecord(
        context.iteration_id,
        context.planning_input_revision,
        "planning",
        actual_input=actual_input,
        source_sequence=state.iteration_index + 1,
        created_at=now_iso(),
        control_generation=control_identity[1],
    )
    assert record.created_at is not None
    with components.planning_scope() as control:
        if not control[2] or control[:2] != control_identity:
            return None, state, context
        current = services.state_port.read_control(state.run_id)
        if (
            current.planning_input_revision != context.planning_input_revision
            or current.planning_eligibility != "plan"
            or context.iteration_id != f"iteration_{current.iteration_index + 1}"
        ):
            return None, state, context
        planning_changes: list[RunChange] = []
        if pending_feedback:
            highest_fb = max(item.revision for item in pending_feedback)
            if (
                1 <= highest_fb <= current.state_revision
                and highest_fb > current.loop_feedback_revision
            ):
                planning_changes.append(ConfirmLoopFeedback(highest_fb))
        planning_changes.extend(
            (
                SetWake(None),
                SetPlanning(consumed_revision=context.planning_input_revision),
                SetIteration(current.iteration_index + 1),
                PutProposal(record),
            )
        )
        try:
            receipt = apply_active_state(
                services,
                state.run_id,
                RunChanges(tuple(planning_changes), record.created_at),
                expected_revision=current.state_revision,
            )
        except RunRevisionConflict:
            return None, state, context
        if pending_feedback:
            pending_feedback.clear()
    state = replace(state, iteration_index=receipt.after.iteration_index)
    return _call_and_finalize(
        services,
        components,
        context,
        state,
        record,
        control_identity,
        receipt,
        pending_feedback=pending_feedback,
    )


def _call_and_finalize(
    services: RunLoopServices,
    components: HarnessComponents,
    context: AgentContext,
    state: RunState,
    record: ProposalRecord,
    control_identity: tuple[str, int],
    input_receipt: RunMutationResult | None,
    *,
    pending_feedback: list[ConfirmLoopFeedback] | None = None,
) -> tuple[GuardrailOutcome | KernelResult | None, RunState, AgentContext]:
    """Always hand the actual call's disposition to its original report owner."""
    preserve_error = True
    finalize = True
    try:
        outcome = _process_proposal_call(
            services, components, context, state, record, control_identity, input_receipt
        )
        result = outcome[0]
        preserve_error = (
            result.result.error is not None
            if isinstance(result, KernelResult)
            else result is not None and result.error is not None
        )
        return outcome
    except (HookYield, RunEvidencePending, RunRevisionConflict):
        finalize = False
        raise
    finally:
        if finalize:
            _finalize_proposal_disposition(
                services, state.run_id, record.iteration_id, preserve_error=preserve_error
            )
            deliver_loop_feedback(
                components,
                state.run_id,
                iteration_hint=record.iteration_id,
                defer_confirm=pending_feedback,
            )


def _resolve_proposal_candidate(
    services: RunLoopServices,
    components: HarnessComponents,
    context: AgentContext,
    state: RunState,
    record: ProposalRecord,
    input_receipt: RunMutationResult | None,
) -> tuple[AgentLoopProposal, tuple[object, dict[str, object]] | None] | KernelResult | None:
    if record.error is not None:
        return failed_kernel_result(
            services=services,
            state=state,
            error=record.error,
            stage="agent_loop",
            reason="agent_loop_failed",
            governance_valid=True,
        )
    if record.candidate_output is not None:
        return (from_json_dict(record.candidate_output, AgentLoopProposal), None)
    assert input_receipt is not None
    return _request_agent_proposal(
        services=services,
        components=components,
        context=context,
        state=state,
        input_receipt=input_receipt,
    )


def _process_proposal_call(
    services: RunLoopServices,
    components: HarnessComponents,
    context: AgentContext,
    state: RunState,
    record: ProposalRecord,
    control_identity: tuple[str, int],
    input_receipt: RunMutationResult | None,
) -> tuple[GuardrailOutcome | KernelResult | None, RunState, AgentContext]:
    """Request, admit and review; the caller owns disposition finalization."""
    proposal_or_error = _resolve_proposal_candidate(
        services, components, context, state, record, input_receipt
    )
    if isinstance(proposal_or_error, KernelResult):
        return _record_model_failure(services, state, context, record, proposal_or_error)
    if proposal_or_error is None:
        # No model entered. Return the original input to Runtime's notification
        # owner instead of allocating more inputs inside this same kernel turn.
        with services.diagnostics.stage(state.run_id, "planning.admission_wait"):
            capture = services.state_port.capture(
                state.run_id, recent_history_limit=state.controls.recent_history_limit
            )
            with services.diagnostics.stage(state.run_id, "run.state.snapshot_copy"):
                latest = capture.materialize().state
        return (
            KernelResult.build(
                state=replace(latest, status="waiting"),
                status="waiting",
                output={"stage": "planning", "reason": "computation_admission_wait"},
            ),
            latest,
            context,
        )
    proposal, coalesced_handoff = proposal_or_error
    retained_checked = False
    if components.checkpoint_gate is not None and proposal.decisions[0].kind in {"signal", "wait"}:
        if coalesced_handoff is not None:
            invocation, candidate = coalesced_handoff
            retain = getattr(invocation, "retain_deferred_proposal")
            retain(candidate)
            coalesced_handoff = None
        retained = services.state_port.read_proposal(state.run_id, record.iteration_id)
        if retained is None or retained.candidate_output is None:
            raise RunEvidencePending("Hook requires the confirmed original candidate.")
        record = retained
        retained_checked = True
        components.checkpoint_gate.checkpoint(
            "before_dispatch", context, control_identity[1], proposal.decisions
        )
    if coalesced_handoff is None and not retained_checked:
        retained = services.state_port.read_proposal(state.run_id, record.iteration_id)
        assert retained is not None
        record = retained
    state, disposition = _accept_proposal(
        services,
        components,
        context,
        state,
        proposal,
        record,
        control_identity,
        handoff=coalesced_handoff,
    )
    components.sync_wake()
    if disposition is None:
        disposition = services.state_port.read_proposal(state.run_id, record.iteration_id)
    assert disposition is not None
    if disposition.status == "failed":
        assert disposition.error is not None
        return (
            failed_kernel_result(
                services=services,
                state=state,
                error=disposition.error,
                stage="runtime",
                reason=disposition.reason_code or "proposal_failed",
                governance_valid=True,
            ),
            state,
            context,
        )
    if disposition.status not in {"accepted", "waited"}:
        return None, state, context
    return _review_accepted_proposal(
        services, context, state, proposal, disposition, control_identity
    )


def _record_model_failure(
    services: RunLoopServices,
    state: RunState,
    context: AgentContext,
    record: ProposalRecord,
    failure: KernelResult,
) -> tuple[KernelResult, RunState, AgentContext]:
    """Retain the failed model call in the canonical proposal history."""
    for attempt in range(3):
        current, retained = services.state_port.read_proposal_with_control(
            state.run_id, record.iteration_id
        )
        if retained is None:
            raise ValueError("Model failure lost its original input.")
        try:
            # The actual model error is retained even when business cancellation
            # won first; this fact update never changes the Run's ending.
            services.state_port.apply(
                state.run_id,
                RunChanges(
                    (
                        PutProposal(
                            replace(
                                retained,
                                status="failed",
                                reason_code="model_failed",
                                error=failure.result.error,
                            )
                        ),
                    ),
                    now_iso(),
                ),
                expected_revision=current.state_revision,
            )
            break
        except RunRevisionConflict:
            if attempt == 2:
                raise
    failed_state = services.state_port.load(state.run_id).state
    return (
        replace(
            failure,
            state=replace(
                failed_state,
                status="failed",
                last_error=failure.result.error,
            ),
        ),
        failed_state,
        context,
    )


def _validate_proposal_admission(
    components: HarnessComponents,
    context: AgentContext,
    proposal: AgentLoopProposal,
) -> tuple[bool, bool, StructuredError | None]:
    read_names = {
        provider.spec.name
        for provider in components.tool_registry.list()
        if provider.spec.invocation_mode == "read_only"
    }
    read_only = all(
        decision.kind == "tool_call"
        and decision.require_payload(ToolCallPayload).tool_name in read_names
        for decision in proposal.decisions
    )
    short_query = is_short_query(proposal.decisions, context)
    if proposal.decisions[0].kind != "wait":
        return (
            short_query,
            read_only,
            validate_decision_group_admission(proposal.decisions, context),
        )
    pending = {
        decision_action_id(ref.decision_group_id, ref.decision_index)
        for ref in context.pending_operations
        if ref.decision_group_id is not None and ref.decision_index is not None
    }
    requirements = proposal.decisions[0].require_payload(WaitPayload).waiting_for
    proposal_error = (
        runtime_error("runtime.wait.unknown_action", "Wait requires an owned pending Action.")
        if any(need.source == "action" and need.action_id not in pending for need in requirements)
        else None
    )
    return short_query, read_only, proposal_error


def _accept_proposal(
    services: RunLoopServices,
    components: HarnessComponents,
    context: AgentContext,
    state: RunState,
    proposal: AgentLoopProposal,
    record: ProposalRecord,
    control_identity: tuple[str, int],
    *,
    handoff: tuple[object, dict[str, object]] | None = None,
) -> tuple[RunState, ProposalRecord | None]:
    """Validate the proposal and atomically compare input and execution authority."""
    committed = False
    try:
        admission_checks = _validate_proposal_admission(components, context, proposal)
        committed = True
        receipt = _commit_proposal_admission(
            services=services,
            run_id=state.run_id,
            proposal=proposal,
            record=record,
            control_identity=control_identity,
            admission_checks=admission_checks,
            handoff=handoff,
        )
    except Exception:
        if not committed and handoff is not None:
            _retain_handoff_fallback(handoff[0], handoff[1])
        raise
    disposition = next(
        (
            updated
            for _, updated in receipt.proposal_changes
            if updated.iteration_id == record.iteration_id
        ),
        None,
    )
    if any(
        updated.status in {"accepted", "waited"} for _, updated in receipt.proposal_changes
    ) and not isinstance(proposal.plan, Unset):
        plan: RunPlan | None = proposal.plan
    else:
        plan = state.active_plan
    next_state = replace(
        state, active_plan=plan, planning_consumed_revision=receipt.after.planning_consumed_revision
    )
    return next_state, disposition


def _prepare_handoff_ticket(
    invocation_port: object | None, acceptance_ticket: object | None, *, has_changes: bool
) -> object | None:
    if invocation_port is None:
        return None
    if not has_changes:
        discard = getattr(invocation_port, "discard_deferred_proposal", None)
        if callable(discard):
            discard()
        return None
    if acceptance_ticket is not None:
        return acceptance_ticket
    finish_return = getattr(invocation_port, "finish_proposal_return", None)
    return finish_return() if callable(finish_return) else None


def _release_uncommitted_handoff(
    invocation_port: object | None,
    acceptance_ticket: object | None,
    candidate_output: dict[str, object] | None,
) -> None:
    if acceptance_ticket is not None:
        discard = getattr(invocation_port, "discard_deferred_proposal", None)
        if callable(discard):
            discard()
    elif invocation_port is not None:
        _retain_handoff_fallback(invocation_port, candidate_output)


def _commit_proposal_admission(
    *,
    services: RunLoopServices,
    run_id: str,
    proposal: AgentLoopProposal,
    record: ProposalRecord,
    control_identity: tuple[str, int],
    admission_checks: tuple[bool, bool, StructuredError | None],
    handoff: tuple[object, dict[str, object]] | None,
) -> RunMutationResult:
    occurred_at = now_iso()
    short_query, read_only, proposal_error = admission_checks
    invocation_port = handoff[0] if handoff is not None else None
    candidate_output = handoff[1] if handoff is not None else None
    acceptance_ticket: object | None = None
    for attempt in range(3):
        try:
            with services.planning_scope() as control:
                facts = services.state_port.read_facts(
                    run_id, RunReadSet(proposal_ids=(record.iteration_id,))
                )
                current = facts.control
                previous = facts.proposals[record.iteration_id]
                plan = facts.header.active_plan
                changes = admit_proposal(
                    ProposalAdmissionFacts(current, previous, plan, short_query),
                    proposal=proposal,
                    record=record,
                    occurred_at=occurred_at,
                    control_valid=control[2] and control[:2] == control_identity,
                    read_only=read_only,
                    proposal_error=proposal_error,
                    control_identity=control_identity,
                )
                acceptance_ticket = _prepare_handoff_ticket(
                    invocation_port, acceptance_ticket, has_changes=bool(changes.changes)
                )
                return services.state_port.apply_admitted_proposal(
                    run_id,
                    changes,
                    expected_revision=current.state_revision,
                    handoff=acceptance_ticket,
                    retain_handoff_on_conflict=True,
                )
        except RunRevisionConflict:
            if attempt == 2:
                if invocation_port is not None:
                    _retain_handoff_fallback(invocation_port, candidate_output)
                raise
        except RunEvidencePending:
            if invocation_port is not None:
                _retain_handoff_fallback(invocation_port, candidate_output)
            raise
        except Exception:
            _release_uncommitted_handoff(invocation_port, acceptance_ticket, candidate_output)
            raise
    raise AssertionError("Proposal admission retries exited unexpectedly.")


def _retain_handoff_fallback(
    invocation_port: object | None, candidate_output: dict[str, object] | None
) -> None:
    retain = getattr(invocation_port, "retain_deferred_proposal", None)
    if callable(retain):
        for attempt in range(3):
            try:
                retain(candidate_output)
                return
            except RunRevisionConflict:
                if attempt == 2:
                    return
            except RunEvidencePending:
                return


def _review_accepted_proposal(
    services: RunLoopServices,
    context: AgentContext,
    state: RunState,
    proposal: AgentLoopProposal,
    disposition: ProposalRecord,
    control_identity: tuple[str, int],
) -> tuple[GuardrailOutcome | KernelResult | None, RunState, AgentContext]:
    """Project the admitted Plan and bind governance results to its proposal record."""
    services.notify_record_delivery(state.run_id)
    context = replace(context, active_plan=state.active_plan)
    if disposition.status == "waited" or disposition.decisions[0].kind == "signal":
        return None, state, context

    return _review_group_with_budget(
        services, context, state, proposal, disposition, control_identity
    )


def _review_group_with_budget(
    services: RunLoopServices,
    context: AgentContext,
    state: RunState,
    proposal: AgentLoopProposal,
    disposition: ProposalRecord,
    control_identity: tuple[str, int],
) -> tuple[GuardrailOutcome | KernelResult | None, RunState, AgentContext]:
    """Bound governance waiting without transferring its real Invocation responsibility."""

    def review() -> GuardrailOutcome:
        with services.guardrails.components.resource_scope() as permitted:
            if not permitted:
                return GuardrailOutcome(
                    status="denied",
                    error=runtime_error(
                        "runtime.control_invalidated", "Governance call authority was revoked."
                    ),
                )
            return services.guardrails.review_group(
                raw_decisions=proposal.decisions,
                context=context,
                control_identity=control_identity,
                group_id=disposition.group_id,
            )

    try:
        guarded = bounded_call(review, state.controls.call_timeout_s, name="lagrange-governance")
    except (RunEvidencePending, RunRevisionConflict):
        raise
    except Exception as exc:  # noqa: BLE001 - contain untrusted governance failures.
        error = governance_failure(exc)
        _retire_governance_group(services, context, disposition, error)
        return (
            failed_kernel_result(
                services=services,
                state=state,
                error=error,
                stage="guardrail",
                reason="guardrail_timeout"
                if error.code == "guardrail.call_timeout"
                else "guardrail_exception",
                governance_valid=False,
            ),
            state,
            context,
        )
    if guarded.status == "denied":
        _retire_governance_group(
            services,
            context,
            disposition,
            guarded.error or runtime_error("guardrail.denied", "Governance denied execution."),
        )
    if guarded.error is not None and guarded.error.code == "runtime.control_invalidated":
        return None, state, context
    return guarded, state, context


def _retire_governance_group(
    services: RunLoopServices,
    context: AgentContext,
    disposition: ProposalRecord,
    error: StructuredError,
) -> None:
    """Seal the original admission before recording proof that no dispatch entered."""
    group_id = disposition.group_id
    assert group_id is not None
    with services.guardrails.components.planning_scope():
        services.state_port.apply(
            context.run_id, RunChanges((RetireUnissuedDecisions((group_id,), error),), now_iso())
        )
    services.notify_record_delivery(context.run_id)


def _finalize_proposal_disposition(
    services: RunLoopServices | HarnessComponents,
    run_id: str,
    iteration_id: str,
    *,
    preserve_error: bool,
) -> None:
    """Publish the final canonical record without replacing a primary stage failure."""
    try:
        current, record = services.state_port.read_proposal_with_control(run_id, iteration_id)
        assert record is not None
        if record.status == "planning":
            receipt = apply_active_state(
                services,
                run_id,
                RunChanges(
                    (
                        PutProposal(
                            replace(
                                record,
                                status="failed",
                                reason_code="invalid_proposal",
                                error=runtime_error(
                                    "agent_proposal.disposition_failed",
                                    "Proposal processing ended before admission completed.",
                                ),
                            )
                        ),
                    ),
                    now_iso(),
                ),
                expected_revision=current.state_revision,
            )
            updated = next(
                (
                    committed
                    for _, committed in receipt.proposal_changes
                    if committed.iteration_id == iteration_id
                ),
                None,
            )
            record = updated or services.state_port.read_proposal(run_id, iteration_id)
            assert record is not None
        services.notify_record_delivery(run_id)
        publish_proposal_disposition(services.diagnostics, run_id, record)
    except (RunEvidencePending, RunRevisionConflict):
        raise
    except Exception as exc:
        if not preserve_error:
            raise
        try:
            _LOGGER.warning(
                "Proposal disposition finalization failed.",
                extra=structured_log_extra(
                    run_id=run_id, iteration_id=iteration_id, error_type=type(exc).__name__
                ),
            )
        except Exception:
            return  # Keep the primary stage failure when its diagnostic receiver also fails.


def _parse_proposal_payload(proposal: object) -> tuple[AgentLoopProposal, dict[str, object]]:
    if not isinstance(proposal, AgentLoopProposal):
        raise TypeError("AgentLoop.next() must return AgentLoopProposal.")
    payload = to_json_dict(proposal)
    if evidence_size(payload) > MAX_CANDIDATE_OUTPUT_BYTES:
        raise EvidenceLimitError(payload, MAX_CANDIDATE_OUTPUT_BYTES)
    return proposal, payload


def _failed_proposal_result(
    services: RunLoopServices, state: RunState, exc: Exception
) -> KernelResult:
    is_timeout = isinstance(exc, TimeoutError)
    return failed_kernel_result(
        services=services,
        state=state,
        error=StructuredError(
            code="agent_loop.timeout" if is_timeout else "agent_loop.exception",
            message=(
                "AgentLoop exceeded its call budget."
                if is_timeout
                else "AgentLoop failed to produce a valid proposal."
            ),
            details=exc.details() if isinstance(exc, EvidenceLimitError) else {},
        ),
        stage="agent_loop",
        reason="agent_loop_failed",
        governance_valid=True,
    )


def _request_agent_proposal(
    *,
    services: RunLoopServices,
    components: HarnessComponents,
    context: AgentContext,
    state: RunState,
    input_receipt: RunMutationResult,
) -> tuple[AgentLoopProposal, tuple[object, dict[str, object]] | None] | KernelResult | None:
    handoff_lock = Lock()
    caller_timed_out = False
    deferred_handoff: tuple[object, dict[str, object]] | None = None
    try:

        def invoke() -> AgentLoopProposal | None:
            nonlocal deferred_handoff
            with components.computation_scope(
                "planner", context.iteration_id, input_receipt
            ) as invocation:
                if invocation is None:
                    return None
                try:
                    with services.diagnostics.stage(
                        state.run_id, "planning", {"iteration_id": context.iteration_id}
                    ):
                        raw = components.agent_loop.next(context)
                    proposal, payload = _parse_proposal_payload(raw)
                    deadline = current_call_deadline()
                    if deadline is not None and monotonic() >= deadline:
                        raise TimeoutError("Planner returned after its call deadline.")
                except (RunEvidencePending, RunRevisionConflict):
                    raise
                except Exception as exc:
                    invocation.retain_proposal(
                        None,
                        runtime_error(
                            "agent_loop.timeout"
                            if isinstance(exc, TimeoutError)
                            else "agent_loop.exception",
                            "Planner returned no valid candidate within its call budget.",
                        ),
                    )
                    raise
                with handoff_lock:
                    if not caller_timed_out:
                        mark_deferred = getattr(invocation, "mark_proposal_deferred", None)
                        if callable(mark_deferred):
                            mark_deferred()
                            deferred_handoff = (invocation, payload)
                            return proposal
                invocation.retain_proposal(payload)
                return proposal

        try:
            timeout_s = state.controls.planner_call_timeout_s or state.controls.call_timeout_s
            proposal = bounded_call(invoke, timeout_s, name="lagrange-next")
        except TimeoutError:
            with handoff_lock:
                caller_timed_out = True
                handoff = deferred_handoff
            if handoff is not None:
                _retain_handoff_fallback(handoff[0], handoff[1])
            raise
        if proposal is None:
            return None
        if deferred_handoff is None:
            proposal, _ = _parse_proposal_payload(proposal)
        return proposal, deferred_handoff
    except (RunEvidencePending, RunRevisionConflict):
        raise
    except Exception as exc:  # noqa: BLE001 - extension failures stay inside the run.
        return _failed_proposal_result(services, state, exc)
