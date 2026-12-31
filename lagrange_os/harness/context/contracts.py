"""AgentLoop context contract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.payloads import error_payload
from lagrange_os.common.serialization import assert_json_safe
from lagrange_os.common.time import normalize_iso
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.devices.contracts import RunDeviceView
from lagrange_os.harness.evaluation.contracts import OutcomeCriterion
from lagrange_os.harness.loop.plan import RunPlan
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.loop.signals import RunInput
from lagrange_os.harness.operations.contracts import OperationRecord, OperationRef
from lagrange_os.harness.orchestration.sub_agents import SubAgentSpec
from lagrange_os.harness.recovery.contracts import RecoveryContext
from lagrange_os.harness.session.decision_groups import DecisionGroup, operation_control_action_id
from lagrange_os.harness.session.run import ExecutionMode
from lagrange_os.harness.tools.contracts import ToolSpec
from lagrange_os.world_state import WorldDevice, WorldState


@dataclass(frozen=True)
class ContextReadQuality:
    """Describe one scoped read without claiming unknown freshness or completeness."""

    status: Literal["available", "stale", "missing"]
    source: str
    observed_at: str | None = None
    source_revision: str | int | None = None
    error: StructuredError | None = None

    def __post_init__(self) -> None:
        if self.status not in {"available", "stale", "missing"}:
            raise ValueError("ContextReadQuality.status is invalid.")
        if not self.source.strip():
            raise ValueError("ContextReadQuality.source must be non-empty.")
        if self.observed_at is not None:
            object.__setattr__(
                self,
                "observed_at",
                normalize_iso(self.observed_at, "ContextReadQuality.observed_at"),
            )

    def to_mapping(self) -> dict[str, object]:
        """Return JSON-safe quality evidence for context traces."""
        return {
            "status": self.status,
            "source": self.source,
            "observed_at": self.observed_at,
            "source_revision": self.source_revision,
            "error": error_payload(self.error),
        }


@dataclass(frozen=True)
class AgentDecisionConstraints:
    """Read-only proposal and admission controls visible to AgentLoop.

    ``allowed_kinds`` only constrains kinds that may appear in concurrent
    decision groups. Fixed singleton rules such as ``ask_human`` and ``finish``
    remain Harness-owned admission rules, not agent-facing profile state.
    """

    max_inflight_operations_per_run: int = 32
    inflight_operations: int = 0
    concurrency_enabled: bool = False
    max_decisions_per_step: int = 1
    allowed_kinds: tuple[str, ...] = ("tool_call", "device_action")
    require_real_device_approval: bool = True
    remaining_control_calls: int = 64
    max_wake_after_s: float = 300.0
    call_timeout_s: float = 30.0
    reserved_query_slots: int = 0

    def __post_init__(self) -> None:
        if self.max_inflight_operations_per_run <= 0 or self.inflight_operations < 0:
            raise ValueError(
                "AgentDecisionConstraints capacity must be positive and usage nonnegative."
            )
        if self.max_decisions_per_step <= 0:
            raise ValueError("AgentDecisionConstraints.max_decisions_per_step must be positive.")
        for kind in self.allowed_kinds:
            if not isinstance(kind, str) or not kind.strip():
                raise ValueError("AgentDecisionConstraints.allowed_kinds must be non-empty.")

    def to_mapping(self) -> dict[str, object]:
        """Return the JSON-safe event/debug projection for these controls."""

        return {
            "max_inflight_operations_per_run": self.max_inflight_operations_per_run,
            "inflight_operations": self.inflight_operations,
            "reserved_query_slots": self.reserved_query_slots,
            "concurrency_enabled": self.concurrency_enabled,
            "max_decisions_per_step": self.max_decisions_per_step,
            "allowed_kinds": self.allowed_kinds,
            "require_real_device_approval": self.require_real_device_approval,
            "remaining_control_calls": self.remaining_control_calls,
            "max_wake_after_s": self.max_wake_after_s,
            "call_timeout_s": self.call_timeout_s,
        }


@dataclass(frozen=True)
class AgentContext:
    """Read-only decision view for AgentLoop and SubAgent planners."""

    run_id: str
    iteration_id: str
    goal: str
    profile: str
    execution_mode: ExecutionMode
    inputs: Mapping[str, object]
    read_only_tools: tuple[ToolSpec, ...]
    action_tools: tuple[ToolSpec, ...]
    delegate_targets: tuple[SubAgentSpec, ...]
    world_state: WorldState | None
    pending_operations: tuple[OperationRef, ...]
    terminal_operation_records: tuple[OperationRecord, ...]
    scene_epoch: int
    decision_constraints: AgentDecisionConstraints = field(default_factory=AgentDecisionConstraints)
    decision_groups: tuple[DecisionGroup, ...] = ()
    available_devices: tuple[WorldDevice, ...] = ()
    run_devices: tuple[RunDeviceView, ...] = ()
    active_plan: RunPlan | None = None
    outcome_criteria: tuple[OutcomeCriterion, ...] = ()
    last_assessment: Mapping[str, object] | None = None
    soft_anomalies: tuple[AnomalyReport, ...] = ()
    wake: Mapping[str, object] | None = None
    remaining_duration_s: float | None = None
    recovery_context: RecoveryContext | None = None
    last_proposal_record: ProposalRecord | None = None
    planning_input_revision: int = 0
    root_run_id: str = ""
    scene_id: str = ""
    world_state_quality: ContextReadQuality = field(
        default_factory=lambda: ContextReadQuality(status="available", source="world_state")
    )

    inbox: tuple[RunInput, ...] = ()
    pending_failure_records: tuple[OperationRecord, ...] = ()

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("AgentContext.run_id must be non-empty.")
        if not self.iteration_id.strip():
            raise ValueError("AgentContext.iteration_id must be non-empty.")
        if not self.goal.strip():
            raise ValueError("AgentContext.goal must be non-empty.")
        if self.planning_input_revision < 0:
            raise ValueError("AgentContext.planning_input_revision must be non-negative.")
        if (
            isinstance(self.scene_epoch, bool)
            or not isinstance(self.scene_epoch, int)
            or self.scene_epoch <= 0
        ):
            raise ValueError(
                "AgentContext.scene_epoch must identify a positive original Scene epoch."
            )
        self._validate_world_state()
        if not all(isinstance(item, RunDeviceView) for item in self.run_devices):
            raise TypeError("AgentContext.run_devices must contain RunDeviceView values.")
        if len({item.device_id for item in self.run_devices}) != len(self.run_devices):
            raise ValueError("AgentContext.run_devices must not repeat a device identity.")
        assert_json_safe(self.inputs)
        for tool in self.read_only_tools:
            if tool.invocation_mode != "read_only":
                raise ValueError("AgentContext.read_only_tools must be read_only tools.")
        for tool in self.action_tools:
            if tool.invocation_mode != "harness_governed":
                raise ValueError("AgentContext.action_tools must be harness_governed tools.")
        if any(not isinstance(group, DecisionGroup) for group in self.decision_groups):
            raise TypeError("AgentContext.decision_groups must contain DecisionGroup values.")
        group_ids = tuple(group.group_id for group in self.decision_groups)
        if len(set(group_ids)) != len(group_ids):
            raise ValueError("AgentContext decision group IDs must be unique.")

    def _validate_world_state(self) -> None:
        world = self.world_state
        if world is None:
            if self.world_state_quality.status != "missing":
                raise ValueError("Missing world_state requires missing read quality.")
            if not self.root_run_id.strip() or not self.scene_id.strip():
                raise ValueError("Missing world_state requires a trusted root/Scene scope.")
            if self.available_devices:
                raise ValueError("Missing world_state cannot advertise available_devices.")
            return
        if self.world_state_quality.status == "missing":
            raise ValueError("Read quality missing cannot contain world_state.")
        if self.scene_id != world.scene.scene_id or self.scene_epoch != world.scene_epoch:
            raise ValueError("WorldState does not match the trusted context scope.")
        if not self.root_run_id.strip() or not self.scene_id.strip():
            raise ValueError("AgentContext requires trusted Run and Scene identities.")

    def has_operation_control_target(self, target_action_id: str) -> bool:
        """Check for a visible original Action; dispatch still requires current authority."""
        return any(
            operation_control_action_id(ref, self.run_id) == target_action_id
            for ref in (
                *self.pending_operations,
                *(record.ref for record in self.terminal_operation_records),
            )
        )

    def run_device(self, device_id: str) -> RunDeviceView | None:
        """Return a local selected-device permission view, never a world authorization."""
        return next((item for item in self.run_devices if item.device_id == device_id), None)

    @property
    def last_decision_group(self) -> DecisionGroup | None:
        """Return the newest group as a convenient derived view."""

        return self.decision_groups[-1] if self.decision_groups else None

    def to_built_event_payload(self) -> dict[str, object]:
        """Return the stable lightweight payload for ``agent_context_built``."""

        last_group = self.last_decision_group
        devices = self.run_devices
        payload: dict[str, object] = {
            "iteration_id": self.iteration_id,
            "profile": self.profile,
            "execution_mode": self.execution_mode,
            "pending_operation_count": len(self.pending_operations),
            "terminal_operation_count": len(self.terminal_operation_records),
            "read_only_tool_names": tuple(tool.name for tool in self.read_only_tools),
            "action_tool_names": tuple(tool.name for tool in self.action_tools),
            "delegate_target_names": tuple(target.name for target in self.delegate_targets),
            "selected_device_ids": tuple(device.device_id for device in devices),
            "available_device_ids": tuple(device.device_id for device in self.available_devices),
            "capability_names": tuple(
                capability.name for device in devices for capability in device.capabilities
            ),
            "last_decision_group_id": (last_group.group_id if last_group is not None else None),
            "last_decision_group_status": (last_group.status if last_group is not None else None),
            "decision_group_ids": tuple(group.group_id for group in self.decision_groups),
            "decision_constraints": self.decision_constraints.to_mapping(),
        }
        payload["world_state"] = (
            self.world_state.to_mapping() if self.world_state is not None else None
        )
        payload["run_devices"] = tuple(device.to_mapping() for device in self.run_devices)
        payload["root_run_id"] = self.root_run_id
        payload["scene_id"] = self.scene_id
        payload["planning_input_revision"] = self.planning_input_revision
        payload["world_state_quality"] = self.world_state_quality.to_mapping()
        return payload
