"""Read original unissued station Actions without assigning device Operation identities."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from lagrange_os.harness.loop.payloads import DeviceActionPayload
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.recovery.business import BusinessActionSource
from lagrange_os.harness.session.decision_groups import DecisionGroup, decision_action_id
from lagrange_os.harness.session.facts import RunReadSet
from lagrange_os.harness.session.state_port import RunEvidencePending
from lagrange_os.runtime.recovery.planner_sources import _available_child, _station_delegation

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def read_action_sources(
    runtime: AgentRuntime, root_id: str, generation: int
) -> tuple[BusinessActionSource, ...]:
    """Read each ordinary child's latest group, never all retained Action history."""
    sources = []
    for child_id in runtime._control.child_run_ids(root_id):
        local = runtime._control.find_snapshot(child_id)
        if (
            local is None
            or not _available_child(local, root_id)
            or runtime._control.find_diagnostic_role(child_id) is not False
        ):
            continue
        group = runtime._state_port.read_latest_group(child_id)
        if group is None:
            continue
        for result in group.results:
            if result.kind != "device_action" or not result.not_dispatched:
                continue
            source = read_action_source(
                runtime,
                root_id,
                child_id,
                decision_action_id(group.group_id, result.decision_index),
                generation,
            )
            if source is not None:
                sources.append(source)
    return tuple(sources)


def read_action_source(
    runtime: AgentRuntime,
    root_id: str,
    child_id: str,
    action_id: str,
    generation: int,
    *,
    active: bool = True,
) -> BusinessActionSource | None:
    """Require canonical refusal, exact grant lineage and no original group Operation."""
    group_id, separator, raw_index = action_id.rpartition(":action:")
    if not separator or not raw_index.isdecimal() or str(int(raw_index)) != raw_index:
        return None
    index = int(raw_index)
    local = runtime._control.find_snapshot(child_id)
    if (
        local is None
        or local.root_run_id != root_id
        or runtime._control.find_diagnostic_role(child_id) is not False
        or (active and not _available_child(local, root_id))
    ):
        return None
    facts = runtime._state_port.read_facts(
        child_id, RunReadSet(group_ids=(group_id,), related_group_ids=(group_id,))
    )
    group = facts.groups.get(group_id)
    if (
        group is None
        or group.root_run_id != root_id
        or group.control_generation is None
        or not 0 < group.control_generation < generation
        or not 0 <= index < len(group.effective_decisions)
        or index in group.dispatch_started
        or facts.group_operation_ids.get(group_id) != ()
        or facts.header.parent_run_id != root_id
        or (active and runtime._state_port.read_latest_group(child_id) != group)
    ):
        return None
    result = next((item for item in group.results if item.decision_index == index), None)
    if (
        result is None
        or result.kind != "device_action"
        or result.status != "failed"
        or not result.not_dispatched
        or result.operation is not None
        or result.error is None
        or result.error.code != "runtime.control_invalidated"
        or result.error.source != "harness.kernel"
        or group.effective_decisions[index].kind != "device_action"
    ):
        return None
    proposal = _accepted_source_proposal(runtime, root_id, child_id, group)
    lineage = _station_delegation(
        runtime, root_id, child_id, facts.header.trigger_action_id, active=active
    )
    if proposal is None or lineage is None:
        return None
    delegation, request = lineage
    if proposal.actual_input is None or proposal.actual_input.get("inputs") != request.inputs:
        return None
    payload = group.effective_decisions[index].require_payload(DeviceActionPayload)
    if not any(
        grant.device_id == payload.device_id and payload.capability in grant.capabilities
        for grant in request.grants
    ):
        return None
    runtime._state_port.read_facts(child_id, expected_revision=facts.revision)
    current = runtime._control.find_snapshot(root_id)
    if current is None or current.generation != generation or not current.recovery_blocked:
        raise RunEvidencePending("Original refused Action containment changed.")
    if (
        runtime._control.find_snapshot(child_id) != local
        or runtime._control.find_diagnostic_role(child_id) is not False
    ):
        raise RunEvidencePending("Original refused Action execution owners changed.")
    return BusinessActionSource(
        child_id, action_id, facts.revision, group, proposal, delegation, request
    )


def _accepted_source_proposal(
    runtime: AgentRuntime,
    root_id: str,
    child_id: str,
    group: DecisionGroup,
) -> ProposalRecord | None:
    proposal = (
        runtime._state_port.read_proposal(child_id, group.iteration_id)
        if group.iteration_id
        else None
    )
    if (
        proposal is None
        or proposal.status != "accepted"
        or proposal.accepted_at is None
        or proposal.group_id != group.group_id
        or proposal.control_generation != group.control_generation
        or proposal.decisions != group.decisions
        or proposal.action_ids
        != tuple(decision_action_id(group.group_id, index) for index in range(len(group.decisions)))
    ):
        return None
    actual = proposal.actual_input
    if (
        not isinstance(actual, Mapping)
        or actual.get("run_id") != child_id
        or actual.get("root_run_id") != root_id
        or actual.get("scene_id") != runtime.scene_scope.scene_id
        or actual.get("scene_epoch") != runtime.scene_scope.scene_epoch
    ):
        return None
    return proposal
