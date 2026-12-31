"""Read canonical uncalled ordinary-child inputs without authorizing their execution."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from lagrange_os.harness.loop.payloads import DelegatePayload
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.harness.orchestration.sub_agents import DelegateRequest
from lagrange_os.harness.recovery.business import BusinessPlannerSource
from lagrange_os.harness.session.decision_groups import DecisionGroup, decision_action_id
from lagrange_os.harness.session.facts import RunReadSet
from lagrange_os.harness.session.state_port import RunEvidencePending

if TYPE_CHECKING:
    from lagrange_os.runtime.control import ControlSnapshot
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def read_planner_sources(
    runtime: AgentRuntime, root_id: str, generation: int
) -> tuple[BusinessPlannerSource, ...]:
    """Read the current input index of each direct ordinary child, never all history."""
    sources = []
    for child_id in runtime._control.child_run_ids(root_id):
        if runtime._control.find_diagnostic_role(child_id) is not False:
            continue
        local = runtime._control.find_snapshot(child_id)
        if local is None or not _available_child(local, root_id):
            continue
        facts = runtime._state_port.read_facts(child_id)
        revision = facts.control.planning_input_revision
        indexed = runtime._state_port.read_facts(
            child_id,
            RunReadSet(proposal_revisions=(revision,)),
            expected_revision=facts.revision,
        )
        record = indexed.latest_proposals.get(revision)
        if record is None or not record.call_was_skipped:
            continue
        source = read_planner_source(
            runtime, root_id, child_id, record.iteration_id, revision, generation
        )
        if source is not None:
            sources.append(source)
    return tuple(sources)


def read_planner_source(
    runtime: AgentRuntime,
    root_id: str,
    child_id: str,
    iteration_id: str,
    input_revision: int,
    generation: int,
    *,
    active: bool = True,
) -> BusinessPlannerSource | None:
    """Require original scope, a sealed uncalled input and its retained parent ownership."""
    local = runtime._control.find_snapshot(child_id)
    if (
        type(input_revision) is not int
        or input_revision < 0
        or local is None
        or local.root_run_id != root_id
        or runtime._control.find_diagnostic_role(child_id) is not False
        or (active and not _available_child(local, root_id))
    ):
        return None
    facts = runtime._state_port.read_facts(
        child_id,
        RunReadSet(proposal_ids=(iteration_id,), proposal_revisions=(input_revision,)),
    )
    record = facts.proposals.get(iteration_id)
    if (
        record is None
        or not _original_input(runtime, record, root_id, child_id, input_revision, generation)
        or not 0 < record.disposition_revision <= facts.revision
        or facts.header.parent_run_id != root_id
        or (
            active
            and (
                facts.control.planning_input_revision != input_revision
                or facts.latest_proposals.get(input_revision) != record
            )
        )
    ):
        return None
    lineage = _station_delegation(
        runtime, root_id, child_id, facts.header.trigger_action_id, active=active
    )
    if lineage is None:
        return None
    delegation, request = lineage
    if (
        record.actual_input is None
        or record.actual_input.get("inputs") != request.inputs
        or delegation.ref.submitted_at is None
    ):
        return None
    runtime._state_port.read_facts(child_id, expected_revision=facts.revision)
    current = runtime._control.find_snapshot(root_id)
    if current is None or current.generation != generation or not current.recovery_blocked:
        raise RunEvidencePending("Original uncalled planner containment changed.")
    if (
        runtime._control.find_snapshot(child_id) != local
        or runtime._control.find_diagnostic_role(child_id) is not False
    ):
        raise RunEvidencePending("Original uncalled planner execution owners changed.")
    return BusinessPlannerSource(
        child_id, iteration_id, input_revision, facts.revision, record, delegation, request
    )


def _available_child(local: ControlSnapshot, root_id: str) -> bool:
    return bool(
        local.root_run_id == root_id
        and local.recovery_blocked
        and not local.closing
        and not local.ending_requested
        and local.terminal is None
        and local.progression is None
        and not local.invocation_owners
        and not local.inflight_invocation_ids
        and not local.pending_control_owners
        and not local.dispatch_owners
        and not local.construction_owners
        and not local.unflushed_local_guards
        and local.execution_admitted
    )


def _original_input(
    runtime: AgentRuntime,
    record: ProposalRecord,
    root_id: str,
    child_id: str,
    revision: int,
    generation: int,
) -> bool:
    actual = record.actual_input
    return bool(
        record.call_was_skipped
        and record.input_revision == revision
        and record.control_generation is not None
        and 0 < record.control_generation < generation
        and record.candidate_output is None
        and record.error is None
        and record.accepted_at is None
        and record.group_id is None
        and not record.action_ids
        and not record.decisions
        and not record.plan_committed
        and record.accepted_plan_update is None
        and isinstance(actual, Mapping)
        and actual.get("run_id") == child_id
        and actual.get("root_run_id") == root_id
        and actual.get("scene_id") == runtime.scene_scope.scene_id
        and actual.get("scene_epoch") == runtime.scene_scope.scene_epoch
        and actual.get("iteration_id") == record.iteration_id
        and actual.get("planning_input_revision") == revision
    )


def _station_delegation(
    runtime: AgentRuntime,
    root_id: str,
    child_id: str,
    trigger_action_id: str | None,
    *,
    active: bool,
) -> tuple[OperationRecord, DelegateRequest] | None:
    registration = runtime._state_port.read_registration(child_id)
    request = registration.delegate
    record = runtime._state_port.read_operation(root_id, child_id)
    if request is None or record is None:
        return None
    ref = record.ref
    if (
        request.parent_run_id != root_id
        or request.child_run_id != child_id
        or request.trigger_action_id != trigger_action_id
        or ref.run_id != root_id
        or ref.operation_id != child_id
        or ref.target_id != child_id
        or ref.kind != "delegation"
        or (active and ref.status != "pending")
        or ref.decision_group_id is None
        or ref.decision_index is None
        or decision_action_id(ref.decision_group_id, ref.decision_index) != trigger_action_id
    ):
        return None
    facts = runtime._state_port.read_facts(
        root_id,
        RunReadSet(group_ids=(ref.decision_group_id,), operation_ids=(child_id,)),
    )
    group = facts.groups.get(ref.decision_group_id)
    index = ref.decision_index
    if (
        group is None
        or group.root_run_id != root_id
        or group.control_generation is None
        or group.control_generation <= 0
        or group.control_generation >= runtime._control.snapshot(root_id).generation
        or not 0 <= index < len(group.effective_decisions)
        or index not in group.dispatch_started
        or facts.operations.get(child_id) != record
        or not any(
            result.decision_index == index
            and result.operation == ref
            and (not active or result.status == "pending")
            for result in group.results
        )
        or group.effective_decisions[index].kind != "delegate"
    ):
        return None
    payload = group.effective_decisions[index].require_payload(DelegatePayload)
    if (
        payload.sub_agent,
        payload.inputs,
        payload.grants,
        payload.goal,
        group.effective_decisions[index].timeout_s,
    ) != (
        request.sub_agent,
        request.inputs,
        request.grants,
        request.goal,
        request.timeout_s,
    ):
        return None
    if not _accepted_parent(runtime, root_id, group):
        return None
    runtime._state_port.read_facts(root_id, expected_revision=facts.revision)
    return record, request


def _accepted_parent(runtime: AgentRuntime, root_id: str, group: DecisionGroup) -> bool:
    accepted = (
        runtime._state_port.read_proposal(root_id, group.iteration_id)
        if group.iteration_id is not None
        else None
    )
    return not (
        accepted is None
        or accepted.status != "accepted"
        or accepted.accepted_at is None
        or accepted.group_id != group.group_id
        or accepted.control_generation != group.control_generation
        or accepted.decisions != group.decisions
        or accepted.action_ids
        != tuple(decision_action_id(group.group_id, index) for index in range(len(group.decisions)))
        or accepted.actual_input is None
        or accepted.actual_input.get("run_id") != root_id
        or accepted.actual_input.get("root_run_id") != root_id
        or accepted.actual_input.get("scene_id") != runtime.scene_scope.scene_id
        or accepted.actual_input.get("scene_epoch") != runtime.scene_scope.scene_epoch
    )
