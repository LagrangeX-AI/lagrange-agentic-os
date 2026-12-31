"""Governed run-loop progression for the Harness kernel."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import replace

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.time import now_iso
from lagrange_os.harness.context.builder import ContextBuilder
from lagrange_os.harness.context.contracts import AgentContext, ContextReadQuality
from lagrange_os.harness.kernel.components import HarnessComponents
from lagrange_os.harness.kernel.decision_group_runner import (
    DecisionGroupRunResult,
    unissued_decision_indexes,
)
from lagrange_os.harness.kernel.governance.admission import is_short_query
from lagrange_os.harness.kernel.proposal_feedback import (
    deliver_loop_feedback,
    flush_deferred_feedback,
)
from lagrange_os.harness.kernel.proposal_stage import (
    propose_and_review_next_group,
    resume_admitted_group,
    resume_returned_proposal,
)
from lagrange_os.harness.kernel.run_services import RunLoopServices, create_run_loop_services
from lagrange_os.harness.kernel.run_transitions import (
    apply_active_state,
    capture_active_state,
    failed_kernel_result,
    kernel_result_from_evaluation,
    kernel_result_from_group_run,
    kernel_result_from_guardrail,
    waiting_kernel_result,
)
from lagrange_os.harness.kernel.types import (
    GuardrailOutcome,
    KernelResult,
    KernelRun,
)
from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.harness.session.decision_groups import DecisionGroup
from lagrange_os.harness.session.facts import (
    ConfirmLoopFeedback,
    MergeOperation,
    PutGroup,
    RetireUnissuedDecisions,
    RunChange,
    RunChanges,
    RunReadSet,
    SetEscalations,
    SetRunOutcome,
)
from lagrange_os.harness.session.planning import iteration_id_for
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunResult, RunSpec
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.session.state_port import (
    RunControlSnapshot,
    RunEvidencePending,
    RunRevisionConflict,
)
from lagrange_os.world_state import (
    WorldState,
    WorldStateServiceError,
)


class HarnessKernel:
    """Advance governed decisions against confirmed Run facts."""

    def run_until_blocked_or_terminal(
        self,
        run: KernelRun,
        components: HarnessComponents,
    ) -> KernelResult:
        """Advance an explicitly registered Run through the shared state port."""
        services = create_run_loop_services(components)
        state = run.state
        admitted_run: KernelRun | None = run
        pending_feedback: list[ConfirmLoopFeedback] = []
        deliver_loop_feedback(
            components,
            state.run_id,
            iteration_hint=f"iteration_{state.iteration_index}",
            defer_confirm=pending_feedback,
        )

        try:
            while True:
                with components.planning_scope() as control:
                    control_identity = control[:2]
                    control_state = components.state_port.read_control(state.run_id)
                blocked = _invocation_blocked_result(components, services, control_state)
                if blocked is not None:
                    return blocked
                resumed = resume_returned_proposal(
                    services=services,
                    components=components,
                    state=state,
                    iteration_index=control_state.iteration_index,
                )
                if resumed is None:
                    resumed = resume_admitted_group(
                        services=services,
                        state=state,
                        control_identity=control_identity,
                    )
                selected = (
                    _propose_next_group(
                        services,
                        components,
                        run,
                        state,
                        admitted_run,
                        pending_feedback=pending_feedback,
                    )
                    if resumed is None
                    else resumed
                )
                admitted_run = None
                if isinstance(selected, KernelResult):
                    return selected
                guarded_or_terminal, state, context = selected
                if guarded_or_terminal is None:
                    continue
                if isinstance(guarded_or_terminal, KernelResult):
                    return guarded_or_terminal
                next_state = _run_group_for_invocation(
                    guarded=guarded_or_terminal,
                    context=context,
                    state=state,
                    services=services,
                    spec=run.spec,
                )
                if isinstance(next_state, KernelResult):
                    return next_state
                state = next_state
        finally:
            flush_deferred_feedback(components, state.run_id, pending_feedback)


def _propose_next_group(
    services: RunLoopServices,
    components: HarnessComponents,
    run: KernelRun,
    state: RunState,
    admitted_run: KernelRun | None,
    *,
    pending_feedback: list[ConfirmLoopFeedback] | None = None,
) -> tuple[GuardrailOutcome | KernelResult | None, RunState, AgentContext] | KernelResult:
    """Fund a new input only after the original accepted group has no unissued work."""
    terminal = _evaluate_previous_group(services=services, state=state, spec=run.spec)
    if terminal is not None:
        return terminal
    control_state = components.state_port.read_control(state.run_id)
    deliver_loop_feedback(
        components,
        state.run_id,
        iteration_hint=f"iteration_{control_state.iteration_index}",
        defer_confirm=pending_feedback,
    )
    unavailable = _planning_unavailable_result(services, state, control_state, pending_feedback)
    if unavailable is not None:
        return unavailable
    state, control_identity = _capture_iteration_state(
        services,
        state.run_id,
        admitted_run=admitted_run,
    )
    initial_iteration = state.iteration_index == run.state.iteration_index
    gate = components.checkpoint_gate
    original = (
        gate.planning_context(
            state.run_id,
            control_identity[0],
            iteration_id_for(state),
            control_identity[1],
            state.planning_input_revision,
        )
        if gate is not None
        else None
    )
    context = original or _build_iteration_context(
        services=services,
        spec=run.spec,
        state=state,
        world_state_snapshot=run.world_state_snapshot if initial_iteration else None,
        world_state_quality=run.world_state_quality if initial_iteration else None,
    )
    if isinstance(context, StructuredError):
        return _world_state_read_failure(services=services, state=state, error=context)
    services.notify_record_delivery(state.run_id)
    return propose_and_review_next_group(
        services=services,
        components=components,
        context=context,
        state=state,
        control_identity=control_identity,
        pending_feedback=pending_feedback,
    )


def _capture_iteration_state(
    services: RunLoopServices,
    run_id: str,
    *,
    admitted_run: KernelRun | None = None,
) -> tuple[RunState, tuple[str, int]]:
    """Capture one decision revision under control and export after releasing all locks."""
    capture = None
    with services.planning_scope() as control:
        identity = control[:2]
        control_state = services.state_port.read_control(run_id)
        if (
            admitted_run is not None
            and admitted_run.state_revision is not None
            and admitted_run.control_identity == identity
            and control_state.state_revision == admitted_run.state_revision
        ):
            # The admitted snapshot already belongs to this exact control/revision.
            # A changed callback or root generation requires a fresh consistent capture.
            state, revision = admitted_run.state, admitted_run.state_revision
        elif control_state.status in ("running", *TERMINAL_RUN_STATUSES):
            capture = services.state_port.capture(
                run_id,
                expected_revision=control_state.state_revision,
                recent_history_limit=control_state.controls.recent_history_limit,
            )
        else:
            capture = capture_active_state(
                services,
                run_id,
                RunChanges((SetRunOutcome("running"),), now_iso()),
                expected_revision=control_state.state_revision,
                recent_history_limit=control_state.controls.recent_history_limit,
            )
    if capture is not None:
        with services.diagnostics.stage(run_id, "run.state.snapshot_copy"):
            snapshot = capture.materialize()
        state, revision = snapshot.state, snapshot.state_revision
    recovery = services.state_port.read_recovery(run_id, expected_revision=revision)
    return replace(state, recovery_context=recovery), identity


def _planning_unavailable_result(
    services: RunLoopServices,
    state: RunState,
    control: RunControlSnapshot,
    pending_feedback: list[ConfirmLoopFeedback] | None,
) -> KernelResult | None:
    """Yield or fail when the current facts cannot fund another ordinary next call."""
    eligibility = control.planning_eligibility
    if eligibility == "exhausted":
        return _max_iterations_failure(services=services, state=state)
    if eligibility == "no_progress":
        return failed_kernel_result(
            services=services,
            state=state,
            error=runtime_error("runtime.no_progress", "No unread input or pending work."),
            stage="runtime",
            reason="no_progress",
            governance_valid=True,
        )
    if eligibility == "waiting":
        return waiting_kernel_result(
            services, state, "awaiting_input", pending_feedback=pending_feedback
        )
    return None


def _invocation_blocked_result(
    components: HarnessComponents, services: RunLoopServices, control: RunControlSnapshot
) -> KernelResult | None:
    """Read only bounded controls until a complete output must be returned."""
    if control.status in TERMINAL_RUN_STATUSES:
        snapshot = components.state_port.load(control.run_id)
        assert snapshot.result is not None
        return KernelResult(state=snapshot.state, result=snapshot.result)
    if not components.can_dispatch(control.run_id):
        output = {"stage": "recovery", "reason": "execution_blocked"}
        provisional = RunResult(run_id=control.run_id, status="waiting", output=output)
        capture = capture_active_state(
            services,
            control.run_id,
            RunChanges((SetRunOutcome("waiting", provisional),), now_iso()),
            recent_history_limit=control.controls.recent_history_limit,
        )
        snapshot = capture.materialize()
        if snapshot.result is not None and snapshot.result.status == "waiting":
            return KernelResult(state=snapshot.state, result=snapshot.result)
        return KernelResult.build(state=snapshot.state, status="waiting", output=output)
    return None


def _run_group_for_invocation(
    *,
    guarded: GuardrailOutcome,
    context: AgentContext,
    state: RunState,
    services: RunLoopServices,
    spec: RunSpec,
) -> RunState | KernelResult:
    """Dispatch one group and yield when Runtime must hand off child execution."""

    next_state = _run_guarded_group(
        guarded=guarded,
        context=context,
        state=state,
        services=services,
    )
    if isinstance(next_state, KernelResult):
        return next_state
    terminal = _evaluate_previous_group(services=services, state=next_state, spec=spec)
    if terminal is not None:
        return terminal
    if any(record.ref.kind == "delegation" for record in next_state.pending_operation_records):
        return waiting_kernel_result(services, next_state, "group_dispatched")
    return next_state


def _build_context(
    builder: ContextBuilder,
    *,
    invocation_scope: Callable[[], AbstractContextManager[bool]],
    spec: RunSpec,
    state: RunState,
    world_state_snapshot: WorldState | None = None,
    world_state_quality: ContextReadQuality | None = None,
) -> AgentContext | StructuredError:
    try:
        return builder.build_bounded(
            invocation_scope=invocation_scope,
            spec=spec,
            state=state,
            world_state_snapshot=world_state_snapshot,
            world_state_quality=world_state_quality,
        )
    except WorldStateServiceError as exc:
        return exc.error


def _build_iteration_context(
    *,
    services: RunLoopServices,
    spec: RunSpec,
    state: RunState,
    world_state_snapshot: WorldState | None = None,
    world_state_quality: ContextReadQuality | None = None,
) -> AgentContext | StructuredError:
    """Build and trace the AgentContext used by one formal loop iteration."""

    with services.diagnostics.stage(state.run_id, "context.build"):
        context_or_error = _build_context(
            services.context_builder,
            invocation_scope=services.guardrails.components.resource_scope,
            spec=spec,
            state=state,
            world_state_snapshot=world_state_snapshot,
            world_state_quality=world_state_quality,
        )
    if isinstance(context_or_error, StructuredError):
        return context_or_error
    services.diagnostics.emit(
        state.run_id,
        "agent_context_built",
        context_or_error.to_built_event_payload(),
    )
    return context_or_error


def _world_state_read_failure(
    *,
    services: RunLoopServices,
    state: RunState,
    error: StructuredError,
) -> KernelResult:
    return failed_kernel_result(
        services=services,
        state=state,
        error=error,
        stage="world_state",
        reason="world_state_read_failed",
        governance_valid=True,
    )


def _evaluate_previous_group(
    *, services: RunLoopServices, state: RunState, spec: RunSpec
) -> KernelResult | None:
    facts = services.state_port.read_facts(state.run_id, RunReadSet(include_latest_group=True))
    group = facts.groups[facts.latest_group_id] if facts.latest_group_id is not None else None
    if group is None or group.finish_result() is None:
        return None
    group, disposition = services.state_port.read_latest_group_with_proposal(state.run_id)
    if group is None or group.finish_result() is None:
        return None
    if disposition is not None and disposition.status == "discarded":
        return None
    finish = group.finish_result()
    if (
        finish is not None
        and finish.error is not None
        and finish.error.code == "runtime.control_invalidated"
    ):
        return None
    evaluated = services.evaluation.evaluate_ready_group(decision_group=group)
    if evaluated.status == "succeeded":
        # The finish, disposition and evaluator-visible history must share one revision.
        with services.diagnostics.stage(state.run_id, "outcome.evaluate"):
            captured = services.state_port.capture(
                state.run_id,
                expected_revision=facts.revision,
                recent_history_limit=state.controls.recent_history_limit,
            )
            state = captured.materialize().state
            evaluated = services.evaluation.evaluate_outcomes(spec=spec, state=state, group=group)
    return kernel_result_from_evaluation(services=services, state=state, evaluated=evaluated)


def _max_iterations_failure(
    *,
    services: RunLoopServices,
    state: RunState,
) -> KernelResult:
    return failed_kernel_result(
        services=services,
        state=state,
        error=runtime_error(
            "runtime.max_iterations_exceeded",
            "Harness max_iterations exceeded.",
        ),
        stage="runtime",
        reason="max_iterations_exceeded",
        governance_valid=True,
    )


def _run_guarded_group(
    *,
    guarded: GuardrailOutcome,
    context: AgentContext,
    state: RunState,
    services: RunLoopServices,
) -> RunState | KernelResult:
    guardrail_result = kernel_result_from_guardrail(
        services=services,
        guarded=guarded,
        state=state,
    )
    if guardrail_result is not None:
        return guardrail_result
    if guarded.group is None:
        error = runtime_error(
            "guardrail.missing_group",
            "GuardrailEngine allowed execution without a DecisionGroup.",
        )
        return failed_kernel_result(
            services=services,
            state=state,
            error=error,
            stage="guardrail",
            reason="guardrail_failed",
            governance_valid=False,
        )
    prepared = _prepare_guarded_dispatch(
        guarded=guarded, state=state, services=services, context=context
    )
    if isinstance(prepared, KernelResult):
        return prepared
    state, group = prepared
    gate = services.guardrails.components.checkpoint_gate
    if gate is not None and not group.dispatch_started:
        assert group.control_generation is not None
        gate.checkpoint(
            "before_dispatch", context, group.control_generation, group.effective_decisions
        )
    group_result = services.group_runner.run(
        group=group,
        context=context,
        max_parallel_dispatches=_max_parallel_dispatches(state),
    )
    settled = _settle_dispatched_group(services, state, context, group_result)
    if group_result.capacity_waiting and not isinstance(settled, KernelResult):
        return waiting_kernel_result(services, settled, "execution_capacity_wait")
    timed_out = next(
        (
            outcome.error
            for outcome in group_result.outcomes
            if outcome.error is not None and outcome.error.code == "execution.call_timeout"
        ),
        None,
    )
    if timed_out is not None and not isinstance(settled, KernelResult):
        return failed_kernel_result(
            services=services,
            state=settled,
            error=timed_out,
            stage="execution",
            reason="dispatch_timeout",
            governance_valid=True,
        )
    return settled


def _group_matches_dispatch_result(
    facts_group: DecisionGroup | None,
    facts_operations: Mapping[str, OperationRecord | None],
    group_result: DecisionGroupRunResult,
) -> DecisionGroup | None:
    canonical = facts_group
    if (
        canonical is None
        or canonical.action_device_ids != group_result.group.action_device_ids
        or canonical.status != group_result.group.status
    ):
        return None
    by_index = {item.decision_index: item for item in canonical.results}
    for result in group_result.group.results:
        current = by_index.get(result.decision_index)
        if current is None or (
            current.status,
            current.not_dispatched,
            current.operation,
            current.error,
        ) != (result.status, result.not_dispatched, result.operation, result.error):
            return None
    for record in group_result.pending_operation_records:
        if facts_operations.get(record.ref.operation_id) is None:
            return None
    for record in group_result.terminal_operation_records:
        existing = facts_operations.get(record.ref.operation_id)
        if existing is None or (
            existing.ref.status,
            existing.settlement_basis,
            existing.outcome,
            existing.stop_confirmed,
            existing.source_evidence,
            existing.error,
        ) != (
            record.ref.status,
            record.settlement_basis,
            record.outcome,
            record.stop_confirmed,
            record.source_evidence,
            record.error,
        ):
            return None
    return canonical


def _settle_dispatched_group(
    services: RunLoopServices,
    state: RunState,
    context: AgentContext,
    group_result: DecisionGroupRunResult,
) -> RunState | KernelResult:
    """Merge dispatch facts before projecting action results and advancing the Run."""
    del context
    op_ids = tuple(
        dict.fromkeys(
            (
                *(r.ref.operation_id for r in group_result.pending_operation_records),
                *(r.ref.operation_id for r in group_result.terminal_operation_records),
                *(r.ref.operation_id for r in state.pending_operation_records),
            )
        )
    )
    # The next loop checks for a retained return on this iteration. Its normal
    # revision checks still apply if a competing write advances the Run.
    iteration = group_result.group.iteration_id
    facts = services.state_port.read_facts(
        state.run_id,
        RunReadSet(
            group_ids=(group_result.group.group_id,),
            operation_ids=op_ids,
            proposal_ids=(iteration,) if iteration is not None else (),
        ),
    )
    clear_escalations = facts.control.has_escalations
    group = (
        None
        if clear_escalations
        else _group_matches_dispatch_result(
            facts.groups[group_result.group.group_id], dict(facts.operations), group_result
        )
    )
    if group is None:
        mutation = apply_active_state(
            services,
            state.run_id,
            _state_after_group_dispatch(group_result, clear_escalations=clear_escalations),
        )
        group = next(
            (
                committed
                for _, committed in mutation.group_changes
                if committed.group_id == group_result.group.group_id
            ),
            None,
        )
        if group is None:
            group = services.state_port.read_group(state.run_id, group_result.group.group_id)
        assert group is not None
    pending_records = tuple(
        record
        for operation_id in op_ids
        if (record := facts.operations.get(operation_id)) is not None
        and record.ref.status == "pending"
    )
    dispatch_state = replace(
        state,
        decision_groups=(group,),
        pending_operation_records=pending_records,
    )
    services.notify_record_delivery(state.run_id)
    run_result = kernel_result_from_group_run(
        services=services,
        group_result=group_result,
        state=dispatch_state,
    )
    if run_result is not None and run_result.state.status != "waiting":
        return run_result
    return dispatch_state


def _evaluate_dispatch_gate(
    services: RunLoopServices,
    run_id: str,
    group: DecisionGroup,
    control: tuple[str, int, bool],
    context: AgentContext,
    occurred_at: str,
) -> tuple[str | None, tuple[RunChange, ...], int, DecisionGroup]:
    facts = services.state_port.read_facts(run_id, RunReadSet(group_ids=(group.group_id,)))
    current = facts.control
    latest = facts.groups[group.group_id]
    if latest is None:
        raise ValueError("Dispatch lost its original admitted group.")
    if (
        latest.dispatch_closed
        or not control[2]
        or (group.root_run_id, group.control_generation) != control[:2]
    ):
        error = runtime_error("runtime.control_invalidated", "Group execution authority expired.")
        return (
            "control_invalidated",
            (RetireUnissuedDecisions((group.group_id,), error),),
            current.state_revision,
            latest,
        )
    if latest.effective_decisions != group.effective_decisions:
        raise ValueError("Dispatch cannot replace fixed reviewed parameters.")
    required = sum(
        latest.effective_decisions[index].kind
        not in {"finish", "query_operation", "cancel_operation"}
        for index in unissued_decision_indexes(latest)
    )
    if required and current.inflight_operation_count + required > current.controls.operation_limit(
        short_query=is_short_query(latest.effective_decisions, context)
    ):
        return (
            "execution_capacity_wait",
            (
                PutGroup(replace(latest, governance_approved=True), reviewed=True),
                SetEscalations(()),
            ),
            current.state_revision,
            latest,
        )
    return None, (), current.state_revision, latest


def _commit_dispatch_gate_attempt(
    *,
    group: DecisionGroup,
    state: RunState,
    services: RunLoopServices,
    context: AgentContext,
    occurred_at: str,
) -> tuple[DecisionGroup | None, str | None]:
    with services.planning_scope() as control:
        blocked_reason, changes, expected_revision, latest = _evaluate_dispatch_gate(
            services, state.run_id, group, control, context, occurred_at
        )
        if not changes:
            return latest, None
        apply_active_state(
            services,
            state.run_id,
            RunChanges(changes, occurred_at),
            expected_revision=expected_revision,
        )
    assert blocked_reason is not None
    return None, blocked_reason


def _prepare_guarded_dispatch(
    *, guarded: GuardrailOutcome, state: RunState, services: RunLoopServices, context: AgentContext
) -> tuple[RunState, DecisionGroup] | KernelResult:
    """Validate current authority and capacity before dispatch entry."""
    assert guarded.group is not None
    group = guarded.group
    occurred_at = now_iso()
    try:
        for attempt in range(3):
            try:
                ready_group, blocked_reason = _commit_dispatch_gate_attempt(
                    group=group,
                    state=state,
                    services=services,
                    context=context,
                    occurred_at=occurred_at,
                )
            except RunRevisionConflict:
                if attempt == 2:
                    raise
                continue
            if ready_group is not None:
                return state, ready_group
            latest_state = (
                capture_active_state(
                    services,
                    state.run_id,
                    RunChanges((), occurred_at),
                    recent_history_limit=state.controls.recent_history_limit,
                )
                .materialize()
                .state
            )
            return KernelResult.build(
                state=replace(latest_state, status="waiting"),
                status="waiting",
                output={"stage": "execution", "reason": blocked_reason},
            )
    except (RunEvidencePending, RunRevisionConflict):
        # The admitted group remains the next owner's responsibility. Neither
        # contention nor an unknown commit is a governance rejection.
        raise
    except Exception as exc:  # noqa: BLE001 - state failures must precede dispatch.
        return failed_kernel_result(
            services=services,
            state=state,
            error=runtime_error("guardrail.dispatch_state_invalid", str(exc)),
            stage="guardrail",
            reason="dispatch_state_invalid",
            governance_valid=False,
        )
    raise AssertionError("Dispatch preparation did not finish its bounded attempts.")


def _state_after_group_dispatch(
    group_result: DecisionGroupRunResult, *, clear_escalations: bool = False
) -> RunChanges:
    """Merge the complete dispatch batch against callback facts in one domain commit."""
    changes: list[RunChange] = [
        PutGroup(group_result.group),
        *(
            MergeOperation(record, only_if_absent=True)
            for record in group_result.pending_operation_records
        ),
        *(MergeOperation(record) for record in group_result.terminal_operation_records),
    ]
    if clear_escalations:
        changes.append(SetEscalations(()))
    return RunChanges(tuple(changes), now_iso())


def _max_parallel_dispatches(state: RunState) -> int:
    return state.controls.decision.max_parallel_dispatches
