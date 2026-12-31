"""AgentContext construction for Harness runs."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import TimeoutError
from contextlib import AbstractContextManager
from dataclasses import replace
from typing import Protocol

from lagrange_os.common.bounded_call import bounded_call
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.time import now_iso, parse_iso
from lagrange_os.harness.context.contracts import (
    AgentContext,
    AgentDecisionConstraints,
    ContextReadQuality,
)
from lagrange_os.harness.devices.interfaces import RuntimeDeviceBridge
from lagrange_os.harness.operations.contracts import OperationRecord, requested_failure_response
from lagrange_os.harness.orchestration.sub_agents import (
    SubAgentRegistry,
    SubAgentSpec,
    sub_agent_specs,
)
from lagrange_os.harness.recovery.contracts import RecoveryContext
from lagrange_os.harness.session.decision_groups import DecisionGroup
from lagrange_os.harness.session.execution_budget import remaining_duration
from lagrange_os.harness.session.planning import inflight_operation_count, iteration_id_for
from lagrange_os.harness.session.run import RunSpec
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.tools.contracts import ToolSpec
from lagrange_os.harness.tools.interfaces import ToolRegistry
from lagrange_os.world_state import (
    ScopedWorldStateReader,
    WorldDevice,
    WorldState,
    WorldStateServiceError,
)


class ContextBuilderComponents(Protocol):
    """Read-only sources used to construct the Agent's scoped decision view."""

    @property
    def world_state_scope(self) -> tuple[str, str, int] | None:
        """Return trusted ownership from composition, independently of provider reads."""
        ...

    @property
    def tool_registry(self) -> ToolRegistry: ...

    @property
    def sub_agent_registry(self) -> SubAgentRegistry: ...

    @property
    def executable_device_ids(self) -> tuple[str, ...]: ...

    @property
    def runtime_device_bridge(self) -> RuntimeDeviceBridge | None:
        """Expose current connection availability without acquiring a device."""
        ...

    @property
    def world_state_reader(self) -> ScopedWorldStateReader: ...


class ContextBuilder:
    """Build the read-only AgentContext projection for AgentLoop."""

    def __init__(self, components: ContextBuilderComponents) -> None:
        self.components = components

    def build_bounded(
        self,
        *,
        spec: RunSpec,
        state: RunState,
        invocation_scope: Callable[[], AbstractContextManager[bool]],
        world_state_snapshot: WorldState | None = None,
        world_state_quality: ContextReadQuality | None = None,
    ) -> AgentContext:
        """Bound input reading while the actual reader retains its drain lease."""

        def read() -> AgentContext:
            with invocation_scope() as permitted:
                if not permitted:
                    raise WorldStateServiceError(
                        runtime_error(
                            "runtime.control_invalidated", "Context read authority was revoked."
                        )
                    )
                return self.build(
                    spec=spec,
                    state=state,
                    world_state_snapshot=world_state_snapshot,
                    world_state_quality=world_state_quality,
                )

        try:
            return bounded_call(read, state.controls.call_timeout_s, name="lagrange-context-read")
        except TimeoutError as error:
            raise WorldStateServiceError(
                runtime_error(
                    "world_state.context_read.timeout", "Context reading exceeded its call budget."
                )
            ) from error

    def build(
        self,
        *,
        spec: RunSpec,
        state: RunState,
        world_state_snapshot: WorldState | None = None,
        world_state_quality: ContextReadQuality | None = None,
        root_run_id: str | None = None,
        scene_id: str | None = None,
        scene_epoch: int | None = None,
        iteration_id: str | None = None,
    ) -> AgentContext:
        """Build one decision view from the current persisted RunState."""
        root_run_id, scene_id, scene_epoch = self._trusted_scope(root_run_id, scene_id, scene_epoch)
        bridge = self.components.runtime_device_bridge
        run_devices = bridge.run_device_views() if bridge is not None else ()
        read_only_tools, action_tools = _tool_specs_for_context(self.components)
        world_state, read_quality = self._read_world_state(
            snapshot=world_state_snapshot,
            quality=world_state_quality,
            root_run_id=root_run_id,
            scene_id=scene_id,
        )
        return AgentContext(
            run_id=state.run_id,
            iteration_id=iteration_id or iteration_id_for(state),
            goal=spec.goal,
            profile=state.profile,
            execution_mode=state.execution_mode,
            inputs=spec.inputs,
            inbox=state.mailbox.pending,
            read_only_tools=read_only_tools,
            action_tools=action_tools,
            delegate_targets=_delegate_targets_for_context(self.components),
            soft_anomalies=state.soft_anomalies,
            remaining_duration_s=remaining_duration(
                state.effective_execution_deadline_at or state.execution_deadline_at,
                sampled=parse_iso(now_iso(), "now"),
            ),
            wake=(
                {
                    "token": state.wake_reservation.token,
                    "due_at": state.wake_reservation.due_at,
                    "reason": "reservation_due"
                    if state.wake_reservation.delivered
                    else "reservation_pending",
                }
                if state.wake_reservation is not None
                else None
            ),
            pending_operations=state.pending_operations,
            pending_failure_records=tuple(
                item for item in state.pending_operation_records if requested_failure_response(item)
            ),
            terminal_operation_records=_visible_terminal_operations(state),
            decision_constraints=_decision_constraints_for_state(state),
            decision_groups=tuple(
                replace(group, root_run_id=None, control_generation=None, evaluation={})
                for group in _visible_decision_groups(state)
            ),
            world_state=world_state,
            available_devices=self._available_devices(world_state, read_quality, run_devices),
            run_devices=run_devices,
            active_plan=state.active_plan,
            outcome_criteria=spec.outcome_criteria,
            last_assessment=state.latest_assessment.feedback() if state.latest_assessment else None,
            recovery_context=_recovery_context_for_state(state),
            planning_input_revision=state.planning_input_revision,
            last_proposal_record=next(
                (
                    replace(
                        record, actual_input=None, candidate_output=None, accepted_plan_update=None
                    )
                    for record in reversed(state.proposal_records)
                    if record.status != "planning"
                ),
                None,
            ),
            root_run_id=root_run_id,
            scene_id=scene_id,
            scene_epoch=scene_epoch,
            world_state_quality=read_quality,
        )

    def _trusted_scope(
        self, root_run_id: str | None, scene_id: str | None, scene_epoch: int | None
    ) -> tuple[str, str, int]:
        """Resolve composition identity without allowing explicit scope substitution."""
        scope = self.components.world_state_scope
        if scope is not None:
            if (
                (root_run_id is not None and root_run_id != scope[0])
                or (scene_id is not None and scene_id != scope[1])
                or (scene_epoch is not None and scene_epoch != scope[2])
            ):
                raise ValueError("Explicit context scope differs from Runtime composition scope.")
            root_run_id, scene_id, scene_epoch = scope
        if not root_run_id or not scene_id or scene_epoch is None:
            raise ValueError("Context construction requires a trusted Run and Scene scope.")
        return root_run_id, scene_id, scene_epoch

    def _read_world_state(
        self,
        *,
        snapshot: WorldState | None,
        quality: ContextReadQuality | None,
        root_run_id: str | None,
        scene_id: str | None,
    ) -> tuple[WorldState | None, ContextReadQuality]:
        # Explicit quality makes None a missing observation, not a request to read again.
        if quality is not None:
            return snapshot, quality
        if snapshot is not None:
            return snapshot, ContextReadQuality(status="available", source="world_state")
        try:
            world = self.components.world_state_reader.get_world_state()
        except WorldStateServiceError as exc:
            if not root_run_id or not scene_id:
                raise
            return None, ContextReadQuality(
                status="missing",
                source="world_state",
                error=exc.error,
            )
        return world, ContextReadQuality(status="available", source="world_state")

    def _available_devices(
        self,
        world: WorldState | None,
        quality: ContextReadQuality,
        run_devices: tuple[object, ...] | None = None,
    ) -> tuple[WorldDevice, ...]:
        if world is None or quality.status != "available":
            return ()
        # Selection uses the same validated snapshot, never a second provider read.
        bridge = self.components.runtime_device_bridge
        if run_devices is None:
            selected = {item.device_id for item in bridge.run_device_views()} if bridge else set()
        else:
            selected = {getattr(item, "device_id") for item in run_devices}
        executable = set(self.components.executable_device_ids)
        return tuple(
            device
            for device in world.devices
            if device.device_id in executable
            and device.device_id not in selected
            and bridge is not None
            and bridge.device_available(device.device_id)
        )


def _tool_specs_for_context(
    components: ContextBuilderComponents,
) -> tuple[tuple[ToolSpec, ...], tuple[ToolSpec, ...]]:
    read_only_tools: list[ToolSpec] = []
    action_tools: list[ToolSpec] = []
    for tool in components.tool_registry.list():
        spec_ = getattr(tool, "spec", None)
        if isinstance(spec_, ToolSpec):
            if spec_.invocation_mode == "read_only":
                read_only_tools.append(spec_)
            else:
                action_tools.append(spec_)
    return tuple(read_only_tools), tuple(action_tools)


def _visible_terminal_operations(state: RunState) -> tuple[OperationRecord, ...]:
    """Bound settled history while retaining every unresolved effect for control."""

    records = state.terminal_operation_records
    recent = {record.ref.operation_id for record in records[-state.controls.recent_history_limit :]}
    return tuple(
        record
        for record in records
        if record.ref.operation_id in recent or record.outcome == "unknown"
    )


def _visible_decision_groups(state: RunState) -> tuple[DecisionGroup, ...]:
    """Expose recent history and the original groups of outstanding responsibilities."""

    groups = state.decision_groups
    retained = {group.group_id for group in groups[-state.controls.recent_history_limit :]}
    retained.update(
        record.ref.decision_group_id
        for record in state.terminal_operation_records
        if record.outcome == "unknown" and record.ref.decision_group_id is not None
    )
    return tuple(group for group in groups if group.group_id in retained or not group.is_terminal())


def _recovery_context_for_state(state: RunState) -> RecoveryContext | None:
    return state.recovery_context


def _delegate_targets_for_context(
    components: ContextBuilderComponents,
) -> tuple[SubAgentSpec, ...]:
    return sub_agent_specs(components.sub_agent_registry.list())


def _decision_constraints_for_state(state: RunState) -> AgentDecisionConstraints:
    controls = state.controls.decision
    return AgentDecisionConstraints(
        max_inflight_operations_per_run=state.controls.max_inflight_operations_per_run,
        reserved_query_slots=state.controls.reserved_query_slots,
        inflight_operations=inflight_operation_count(state),
        remaining_control_calls=max(0, state.controls.max_control_calls - state.control_calls),
        max_wake_after_s=state.controls.max_wake_after_s,
        call_timeout_s=state.controls.call_timeout_s,
        concurrency_enabled=controls.concurrency_enabled,
        max_decisions_per_step=controls.max_decisions_per_step,
        allowed_kinds=controls.allowed_kinds,
        require_real_device_approval=state.controls.require_real_device_approval,
    )
