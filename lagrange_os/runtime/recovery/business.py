"""Event-driven, no-motion business diagnosis under the original recovery fence."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, cast

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import UNSET, to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.harness.context.contracts import AgentContext, ContextReadQuality
from lagrange_os.harness.kernel.decision_group_runner import DecisionGroupRunner
from lagrange_os.harness.kernel.execution import ExecutionEngine
from lagrange_os.harness.kernel.governance.engine import GuardrailEngine
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.loop.interfaces import AgentLoop, AgentLoopProposal
from lagrange_os.harness.loop.payloads import DelegatePayload, ToolCallPayload
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.orchestration.sub_agents import find_sub_agent_provider
from lagrange_os.harness.recovery.business import (
    BusinessActionRecoveryProposal,
    BusinessDiagnosticLane,
    BusinessPlannerRecoveryProposal,
    BusinessRecoveryContext,
    BusinessRecoveryLoop,
    BusinessRecoveryProposal,
)
from lagrange_os.harness.session.decision_groups import DecisionGroup, decision_action_id
from lagrange_os.harness.session.facts import (
    MergeOperation,
    PutGroup,
    PutProposal,
    RetireUnissuedDecisions,
    RunChange,
    RunChanges,
    SetMetadata,
)
from lagrange_os.harness.session.state_port import RunEvidencePending, RunRevisionConflict
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.operations.invocations import resource_scope
from lagrange_os.runtime.recovery.action_sources import read_action_source, read_action_sources
from lagrange_os.runtime.recovery.diagnostic_children import settle_expired_diagnostic_child
from lagrange_os.runtime.recovery.planner_sources import read_planner_source, read_planner_sources

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime

_METADATA = "business_diagnostics"


def validate_decision(
    runtime: AgentRuntime, run_id: str, decision: AgentDecision, *, child_finish: bool = False
) -> None:
    """Admit no-motion inspection, formal human verification and business guidance."""
    components = runtime._components[run_id]
    safe = decision.kind in {"wait", "ask_human"}
    if decision.kind == "finish":
        safe = child_finish or runtime._control.is_diagnostic_run(run_id)
    if decision.kind == "tool_call":
        name = decision.require_payload(ToolCallPayload).tool_name
        safe = any(
            tool.spec.name == name
            and (tool.spec.invocation_mode == "read_only" or tool.spec.recovery_verification)
            for tool in components.tool_registry.list()
        )
    if decision.kind == "delegate":
        payload = decision.require_payload(DelegatePayload)
        provider = find_sub_agent_provider(components.sub_agent_registry.list(), payload.sub_agent)
        safe = bool(
            not payload.grants
            and provider is not None
            and provider.spec.execution_role == "business_diagnostics"
            and not provider.spec.required_devices
        )
    if not safe:
        raise RuntimeContractError(
            "runtime.business_diagnostics.unsafe_decision",
            "Business diagnostics permits inspection, formal verification and grant-free guidance.",
        )


class DiagnosticLoop:
    """Validate every diagnostic child proposal before normal Harness admission."""

    def __init__(self, runtime: AgentRuntime, run_id: str, loop: AgentLoop) -> None:
        self._runtime, self._run_id, self._loop = runtime, run_id, loop

    def __getattr__(self, name: str) -> object:
        return getattr(self._loop, name)

    def next(self, context: AgentContext) -> AgentLoopProposal:
        """Keep ordinary child governance while denying physical and mutating proposals."""
        proposal = self._loop.next(context)
        for decision in proposal.decisions:
            validate_decision(self._runtime, self._run_id, decision, child_finish=True)
        return proposal


def recovery_context(
    runtime: AgentRuntime,
    root_id: str,
    *,
    expected_generation: int | None = None,
    expected_revision: int | None = None,
) -> BusinessRecoveryContext:
    """Read one confirmed original root and reject a stale caller's scope."""
    for attempt in range(3):
        try:
            return _read_context(
                runtime,
                root_id,
                expected_generation=expected_generation,
                expected_revision=expected_revision,
            )
        except RunRevisionConflict:
            if expected_revision is not None or attempt == 2:
                raise
    raise AssertionError("Diagnostic context read did not resolve its original revision.")


def _read_context(
    runtime: AgentRuntime,
    root_id: str,
    *,
    expected_generation: int | None,
    expected_revision: int | None,
) -> BusinessRecoveryContext:
    local = runtime._control.snapshot(root_id)
    if (
        local.root_run_id != root_id
        or not local.recovery_blocked
        or local.closing
        or local.ending_requested
        or local.terminal is not None
        or (expected_generation is not None and local.generation != expected_generation)
    ):
        raise RuntimeContractError(
            "runtime.business_diagnostics.scope_invalid",
            "Original diagnostic scope is unavailable.",
        )
    facts = runtime._state_port.read_facts(root_id, expected_revision=expected_revision)
    recovery = runtime._state_port.read_recovery(root_id, expected_revision=facts.revision)
    if recovery is None:
        raise RunEvidencePending("Original recovery facts are unavailable.")
    spec = runtime._state_port.read_run_spec(root_id)
    saved = facts.header.metadata.get(_METADATA)
    group_id = saved.get("group_id") if isinstance(saved, Mapping) else None
    group = runtime._state_port.read_group(root_id, group_id) if isinstance(group_id, str) else None
    lanes = _read_lanes(runtime, root_id, saved)
    planners = read_planner_sources(runtime, root_id, local.generation)
    actions = read_action_sources(runtime, root_id, local.generation)
    runtime._state_port.read_facts(root_id, expected_revision=facts.revision)
    if runtime._control.snapshot(root_id).generation != local.generation:
        raise RunEvidencePending("Original diagnostic generation changed.")
    return BusinessRecoveryContext(
        root_id,
        runtime.scene_scope.scene_id,
        runtime.scene_scope.scene_epoch,
        local.generation,
        facts.revision,
        recovery,
        spec.inputs,
        group,
        lanes,
        planners,
        actions,
    )


def _read_lanes(
    runtime: AgentRuntime, root_id: str, saved: object
) -> tuple[BusinessDiagnosticLane, ...]:
    if not isinstance(saved, Mapping):
        return ()
    lanes = saved.get("lanes", ())
    if not isinstance(lanes, (tuple, list)):
        raise RunEvidencePending("Original diagnostic lane index is invalid.")
    result: list[BusinessDiagnosticLane] = []
    seen = set()
    sources = set()
    for lane in lanes:
        if not isinstance(lane, Mapping):
            raise RunEvidencePending("Original diagnostic lane source is invalid.")
        identity = _lane_identity(lane)
        keys = lane.get("group_ids")
        if not isinstance(keys, (tuple, list)) or not keys:
            raise RunEvidencePending("Original diagnostic lane group index is invalid.")
        if identity in sources:
            raise RunEvidencePending("Original diagnostic source identity is duplicated.")
        sources.add(identity)
        _read_lane_source(runtime, root_id, identity)
        groups = []
        for key in keys:
            if not isinstance(key, str) or key in seen:
                raise RunEvidencePending("Original diagnostic group identity is duplicated.")
            seen.add(key)
            group = runtime._state_port.read_group(root_id, key)
            if group is None or group.root_run_id != root_id:
                raise RunEvidencePending("Original diagnostic lane groups are unavailable.")
            _validate_lane_group(runtime, root_id, group, identity)
            groups.append(group)
        result.append(
            BusinessDiagnosticLane(
                identity[0],
                identity[1],
                tuple(groups),
                identity[2],
                identity[3],
                "uncalled_planner"
                if identity[2] is not None
                else ("not_device_operation" if identity[4] is not None else "device_operation"),
                identity[4],
            )
        )
    return tuple(result)


def _lane_identity(
    value: Mapping[str, object],
) -> tuple[str, str | None, str | None, int | None, str | None]:
    run, operation = value.get("source_run_id"), value.get("source_operation_id")
    iteration, revision = value.get("source_iteration_id"), value.get("source_input_revision")
    action = value.get("source_action_id")
    if not isinstance(run, str) or not run:
        raise RunEvidencePending("Original diagnostic source Run is invalid.")
    if (
        isinstance(operation, str)
        and operation
        and iteration is None
        and revision is None
        and action is None
        and value.get("source_kind", "device_operation") == "device_operation"
    ):
        return run, operation, None, None, None
    if (
        operation is None
        and isinstance(iteration, str)
        and iteration
        and type(revision) is int
        and revision >= 0
        and action is None
        and value.get("source_kind", "uncalled_planner") == "uncalled_planner"
    ):
        return run, None, iteration, revision, None
    if (
        operation is None
        and iteration is None
        and revision is None
        and isinstance(action, str)
        and action
        and value.get("source_kind", "not_device_operation") == "not_device_operation"
    ):
        return run, None, None, None, action
    raise RunEvidencePending("Original diagnostic source identity is invalid.")


def _read_lane_source(
    runtime: AgentRuntime,
    root_id: str,
    identity: tuple[str, str | None, str | None, int | None, str | None],
) -> None:
    run, operation, iteration, revision, action = identity
    if operation is not None:
        source = runtime.operation_context(run, operation)
        if (
            source is not None
            and source.root_run_id == root_id
            and source.record.ref.kind == "device"
        ):
            return
    elif action is not None:
        if (
            read_action_source(
                runtime,
                root_id,
                run,
                action,
                runtime._control.snapshot(root_id).generation,
                active=False,
            )
            is not None
        ):
            return
    elif iteration is not None and revision is not None:
        if (
            read_planner_source(
                runtime,
                root_id,
                run,
                iteration,
                revision,
                runtime._control.snapshot(root_id).generation,
                active=False,
            )
            is not None
        ):
            return
    raise RunEvidencePending("Original diagnostic source belongs to another scope.")


def _validate_lane_group(
    runtime: AgentRuntime,
    root_id: str,
    group: DecisionGroup,
    identity: tuple[str, str | None, str | None, int | None, str | None],
) -> None:
    record = (
        runtime._state_port.read_proposal(root_id, group.iteration_id)
        if group.iteration_id is not None
        else None
    )
    output = record.candidate_output if record is not None else None
    actual = record.actual_input if record is not None else None
    original_context = (
        actual.get("business_recovery_context") if isinstance(actual, Mapping) else None
    )
    if (
        record is None
        or record.status != "accepted"
        or record.group_id != group.group_id
        or record.control_generation != group.control_generation
        or record.action_ids != (decision_action_id(group.group_id, 0),)
        or record.decisions != group.decisions
        or not isinstance(output, Mapping)
        or _lane_identity(output) != identity
        or not isinstance(original_context, Mapping)
        or original_context.get("root_run_id") != root_id
        or original_context.get("scene_id") != runtime.scene_scope.scene_id
        or original_context.get("scene_epoch") != runtime.scene_scope.scene_epoch
        or original_context.get("control_generation") != group.control_generation
    ):
        raise RunEvidencePending("Diagnostic source differs from its original accepted proposal.")


def schedule(runtime: AgentRuntime, root_id: str) -> bool:
    """Use independent query capacity without granting ordinary root progression."""
    components = runtime._components.get(root_id)
    if components is not None and callable(getattr(components.agent_loop, "recover", None)):
        runtime._work.submit_call(
            "query",
            f"business-diagnostics:{root_id}",
            partial(advance, runtime, root_id),
            run_id=root_id,
            refresh=True,
        )
        return True
    return False


def advance(runtime: AgentRuntime, root_id: str) -> None:
    """Consume a changed diagnostic input once; all provider effects use original Actions."""
    local = runtime._control.find_snapshot(root_id)
    if local is None or not local.recovery_blocked or local.closing or local.ending_requested:
        return
    if local.progression is not None or any(
        call.request.kind == "plan" and not call.returned
        for call in runtime._control.calls.invocations(root_id)
    ):
        return
    try:
        context = recovery_context(runtime, root_id)
        previous = context.diagnostic_group
        for lane in context.diagnostic_lanes:
            for group in lane.groups:
                if any(result.status == "pending" for result in group.results):
                    settle_expired_diagnostic_child(
                        runtime, replace(context, diagnostic_group=group), group
                    )
        if (
            previous is not None
            and any(result.status == "pending" for result in previous.results)
            and not any(previous in lane.groups for lane in context.diagnostic_lanes)
        ):
            settle_expired_diagnostic_child(runtime, context, previous)
            return
        if _advance_context(runtime, context):
            from lagrange_os.runtime.recovery.coordinator import resume_planning
            from lagrange_os.runtime.recovery.scope import read_recovery_evidence

            evidence = read_recovery_evidence(runtime, root_id)
            if evidence.generation == context.control_generation:
                resume_planning(runtime, evidence)
    except RunRevisionConflict:
        runtime._recovery.submit(root_id)
    except RunEvidencePending:
        return
    except RuntimeContractError as error:
        if error.code != "runtime.business_diagnostics.scope_invalid":
            raise
        current = runtime._control.find_snapshot(root_id)
        if (
            current is not None
            and current.recovery_blocked
            and not (current.closing or current.ending_requested or current.terminal is not None)
        ):
            raise


def _advance_context(runtime: AgentRuntime, context: BusinessRecoveryContext) -> bool:
    """Yield to ordinary planning when the business loop has no diagnostic action."""
    root_id = context.root_run_id
    port = runtime._state_port
    unexecuted = next(
        (group for lane in context.diagnostic_lanes for group in lane.groups if not group.results),
        None,
    )
    if unexecuted is not None:
        context = replace(context, diagnostic_group=unexecuted)
    previous = context.diagnostic_group
    if previous is not None and not previous.results:
        if previous.control_generation != context.control_generation:
            if _settle_expired_unissued_group(runtime, context, previous):
                runtime._recovery.submit(root_id)
            return False
        _execute_group(runtime, context, previous)
        return False
    digest = stable_json_hash(
        {
            "generation": context.control_generation,
            "recovery": to_json_dict(context.recovery_context),
            "group": to_json_dict(previous) if previous is not None else None,
            "lanes": [to_json_dict(lane) for lane in context.diagnostic_lanes],
            "uncalled_planners": [to_json_dict(item) for item in context.uncalled_planners],
            "not_dispatched_actions": [
                to_json_dict(item) for item in context.not_dispatched_actions
            ],
        }
    )
    facts = port.read_facts(root_id, expected_revision=context.state_revision)
    saved = facts.header.metadata.get(_METADATA)
    if isinstance(saved, Mapping) and saved.get("input_digest") == digest:
        return previous is None or previous.status != "pending"
    count = saved.get("action_count", 0) if isinstance(saved, Mapping) else 0
    if type(count) is not int or count >= facts.header.controls.max_iterations:
        return True
    components = runtime._components[root_id]
    with resource_scope(runtime, root_id):
        proposal = cast(BusinessRecoveryLoop, components.agent_loop).recover(context)
    scoped = (
        proposal
        if isinstance(
            proposal,
            (
                BusinessRecoveryProposal,
                BusinessPlannerRecoveryProposal,
                BusinessActionRecoveryProposal,
            ),
        )
        else None
    )
    if scoped is not None:
        _validate_lane(context, scoped)
    elif proposal is not None and context.diagnostic_lanes:
        raise RuntimeContractError(
            "runtime.business_diagnostics.source_required",
            "Scoped diagnostic progress requires its original source identity.",
        )
    current = runtime._control.snapshot(root_id)
    if (
        current.generation != context.control_generation
        or current.closing
        or current.ending_requested
    ):
        return False
    if isinstance(scoped, BusinessPlannerRecoveryProposal):
        original = next(
            item
            for item in context.uncalled_planners
            if (item.source_run_id, item.source_iteration_id, item.source_input_revision)
            == (scoped.source_run_id, scoped.source_iteration_id, scoped.source_input_revision)
        )
        if (
            read_planner_source(
                runtime,
                root_id,
                scoped.source_run_id,
                scoped.source_iteration_id,
                scoped.source_input_revision,
                context.control_generation,
            )
            != original
        ):
            raise RunEvidencePending("Original uncalled planner changed during recovery callback.")
    elif isinstance(scoped, BusinessActionRecoveryProposal):
        original_action = next(
            item
            for item in context.not_dispatched_actions
            if (item.source_run_id, item.source_action_id)
            == (scoped.source_run_id, scoped.source_action_id)
        )
        if (
            read_action_source(
                runtime,
                root_id,
                scoped.source_run_id,
                scoped.source_action_id,
                context.control_generation,
            )
            != original_action
        ):
            raise RunEvidencePending("Original refused Action changed during recovery callback.")
    unwrapped = scoped.proposal if scoped is not None else proposal
    decision = _diagnostic_proposal(runtime, root_id, cast(AgentLoopProposal | None, unwrapped))
    metadata = dict(facts.header.metadata)
    group = None
    changes: list[RunChange] = []
    if decision is not None:
        group, record = _accepted_diagnostic_group(context, decision, proposal, digest)
        changes.extend((PutProposal(record), PutGroup(group)))
    metadata[_METADATA] = {
        "input_digest": digest,
        "action_count": count + (decision is not None),
        "group_id": group.group_id
        if group is not None
        else (previous.group_id if previous is not None else None),
        "lanes": _lane_metadata(context, scoped, group),
    }
    changes.append(SetMetadata(metadata))
    port.apply(
        root_id, RunChanges(tuple(changes), now_iso()), expected_revision=context.state_revision
    )
    if group is not None:
        _execute_group(runtime, context, group)
        return False
    return previous is None or previous.status != "pending"


def _accepted_diagnostic_group(
    context: BusinessRecoveryContext,
    decision: AgentDecision,
    proposal: BusinessRecoveryProposal
    | BusinessPlannerRecoveryProposal
    | BusinessActionRecoveryProposal
    | AgentLoopProposal
    | None,
    digest: str,
) -> tuple[DecisionGroup, ProposalRecord]:
    iteration_id = f"business_{context.control_generation}_{digest}"
    created_at = now_iso()
    group = DecisionGroup(
        iteration_id,
        (decision,),
        created_at=created_at,
        iteration_id=iteration_id,
        root_run_id=context.root_run_id,
        control_generation=context.control_generation,
    )
    record = ProposalRecord(
        iteration_id,
        context.state_revision,
        "accepted",
        group_id=group.group_id,
        action_ids=(decision_action_id(group.group_id, 0),),
        decisions=(decision,),
        accepted_at=created_at,
        created_at=created_at,
        source_sequence=context.state_revision + 1,
        control_generation=context.control_generation,
        actual_input={
            "run_id": context.root_run_id,
            "iteration_id": iteration_id,
            "business_recovery_context": to_json_dict(context),
        },
        candidate_output=to_json_dict(proposal),
        input_schema="lagrange_os.BusinessRecoveryContext.v1",
        mapping_version="lagrange_os.business_recovery_context.v1",
    )
    return group, record


def _validate_lane(
    context: BusinessRecoveryContext,
    proposal: BusinessRecoveryProposal
    | BusinessPlannerRecoveryProposal
    | BusinessActionRecoveryProposal,
) -> None:
    identity = _lane_identity(to_json_dict(proposal))
    if isinstance(proposal, BusinessPlannerRecoveryProposal):
        valid = any(
            (
                source.source_run_id,
                None,
                source.source_iteration_id,
                source.source_input_revision,
                None,
            )
            == identity
            for source in context.uncalled_planners
        )
    elif isinstance(proposal, BusinessActionRecoveryProposal):
        valid = any(
            (source.source_run_id, None, None, None, source.source_action_id) == identity
            for source in context.not_dispatched_actions
        )
    else:
        valid = any(
            (record.ref.run_id, record.ref.operation_id, None, None, None) == identity
            and record.ref.kind == "device"
            for record in context.recovery_context.affected_operation_records
        )
    if not valid:
        raise RuntimeContractError(
            "runtime.business_diagnostics.source_invalid",
            "Diagnostic source must identify an original affected device Operation "
            "or uncalled input or refused Action.",
        )
    for lane in context.diagnostic_lanes:
        if _lane_identity(to_json_dict(lane)) != identity:
            continue
        if any(
            not group.results
            or any(result.status in {"pending", "uncertain"} for result in group.results)
            for group in lane.groups
        ):
            raise RuntimeContractError(
                "runtime.business_diagnostics.source_pending",
                "Original source retains its pending diagnostic responsibility.",
            )


def _lane_metadata(
    context: BusinessRecoveryContext,
    proposal: BusinessRecoveryProposal
    | BusinessPlannerRecoveryProposal
    | BusinessActionRecoveryProposal
    | None,
    group: DecisionGroup | None,
) -> list[dict[str, object]]:
    lanes: list[dict[str, object]] = [
        {
            "source_run_id": lane.source_run_id,
            "source_operation_id": lane.source_operation_id,
            "source_iteration_id": lane.source_iteration_id,
            "source_input_revision": lane.source_input_revision,
            "source_kind": lane.source_kind,
            "source_action_id": lane.source_action_id,
            "group_ids": [item.group_id for item in lane.groups],
        }
        for lane in context.diagnostic_lanes
    ]
    if proposal is not None and group is not None:
        identity = _lane_identity(to_json_dict(proposal))
        for lane in lanes:
            if _lane_identity(lane) == identity:
                cast(list[str], lane["group_ids"]).append(group.group_id)
                break
        else:
            lanes.append(
                {
                    "source_run_id": identity[0],
                    "source_operation_id": identity[1],
                    "source_iteration_id": identity[2],
                    "source_input_revision": identity[3],
                    "source_action_id": identity[4],
                    "source_kind": "uncalled_planner"
                    if identity[2] is not None
                    else (
                        "not_device_operation" if identity[4] is not None else "device_operation"
                    ),
                    "group_ids": [group.group_id],
                }
            )
    return lanes


def _settle_expired_unissued_group(
    runtime: AgentRuntime,
    context: BusinessRecoveryContext,
    group: DecisionGroup,
) -> bool:
    """Retire stale diagnostic proposals without changing any issued execution evidence."""
    root_id = context.root_run_id
    if (
        group.root_run_id != root_id
        or group.control_generation is None
        or group.control_generation >= context.control_generation
        or context.diagnostic_group != group
        or group.dispatch_started
        or group.dispatch_closed
        or group.results
        or len(group.effective_decisions) != 1
        or runtime.scene_scope.scene_id != context.scene_id
        or runtime.scene_scope.scene_epoch != context.scene_epoch
    ):
        return False
    validate_decision(runtime, root_id, group.effective_decisions[0])
    error = StructuredError(
        "runtime.control_invalidated",
        "Diagnostic Action was not dispatched because its original control generation expired.",
        source="runtime",
    )
    runtime._state_port.apply(
        root_id,
        RunChanges((RetireUnissuedDecisions((group.group_id,), error),), now_iso()),
        expected_revision=context.state_revision,
    )
    return True


def _diagnostic_proposal(
    runtime: AgentRuntime, root_id: str, proposal: AgentLoopProposal | None
) -> AgentDecision | None:
    if proposal is None:
        return None
    if (
        not isinstance(proposal, AgentLoopProposal)
        or len(proposal.decisions) != 1
        or proposal.wake_after_s is not None
        or proposal.plan is not UNSET
        or proposal.applied_input_ids
    ):
        raise RuntimeContractError(
            "runtime.business_diagnostics.invalid_proposal",
            "Diagnostics requires one bounded Action.",
        )
    decision = proposal.decisions[0]
    validate_decision(runtime, root_id, decision)
    return None if decision.kind == "wait" else decision


def _execute_group(
    runtime: AgentRuntime, source: BusinessRecoveryContext, group: DecisionGroup
) -> None:
    root_id = source.root_run_id
    if runtime._control.snapshot(root_id).generation != group.control_generation:
        current = recovery_context(runtime, root_id)
        if _settle_expired_unissued_group(runtime, current, group):
            runtime._recovery.submit(root_id)
        return
    action_id = decision_action_id(group.group_id, 0)
    runtime._control.authorize_diagnostic_action(
        root_id, action_id, root_run_id=root_id, generation=source.control_generation
    )
    components = runtime._components[root_id]

    @contextmanager
    def diagnostic_planning_scope():
        yield (
            root_id,
            source.control_generation,
            runtime._control.diagnostic_action_permitted(root_id, action_id),
        )

    limited = replace(
        components,
        can_dispatch=lambda run: (
            run == root_id and runtime._control.diagnostic_action_permitted(run, action_id)
        ),
        planning_scope=diagnostic_planning_scope,
    )
    spec = runtime._state_port.read_run_spec(root_id)
    accepted = runtime._state_port.read_proposal(root_id, group.group_id)
    if accepted is None or accepted.group_id != group.group_id or accepted.status != "accepted":
        raise RunEvidencePending("Diagnostic action lost its accepted proposal.")
    agent_context = AgentContext(
        root_id,
        group.group_id,
        spec.goal,
        spec.profile,
        runtime._scene_profile.execution_mode,
        spec.inputs,
        tuple(
            tool.spec
            for tool in components.tool_registry.list()
            if tool.spec.invocation_mode == "read_only"
        ),
        tuple(
            tool.spec for tool in components.tool_registry.list() if tool.spec.recovery_verification
        ),
        tuple(
            provider.spec
            for provider in components.sub_agent_registry.list()
            if provider.spec.execution_role == "business_diagnostics"
        ),
        None,
        (),
        (),
        source.scene_epoch,
        root_run_id=root_id,
        scene_id=source.scene_id,
        recovery_context=source.recovery_context,
        planning_input_revision=accepted.input_revision,
        world_state_quality=ContextReadQuality("missing", "os_persisted_original_operations"),
    )
    guarded = GuardrailEngine(limited, runtime._diagnostics).review_group(
        raw_decisions=group.decisions,
        context=agent_context,
        control_identity=(root_id, source.control_generation),
        group_id=group.group_id,
    )
    if guarded.status != "allowed" or guarded.group is None:
        if guarded.error is not None:
            runtime._state_port.apply(
                root_id,
                RunChanges((RetireUnissuedDecisions((group.group_id,), guarded.error),), now_iso()),
            )
        return
    group = guarded.group
    for decision in group.effective_decisions:
        validate_decision(runtime, root_id, decision)
    runner = DecisionGroupRunner(ExecutionEngine(limited, runtime._diagnostics))
    result = runner.run(group=group, context=agent_context)
    runtime._state_port.apply(
        root_id,
        RunChanges(
            (
                PutGroup(result.group),
                *(
                    MergeOperation(record, only_if_absent=True)
                    for record in result.pending_operation_records
                ),
                *(MergeOperation(record) for record in result.terminal_operation_records),
            ),
            now_iso(),
        ),
    )
