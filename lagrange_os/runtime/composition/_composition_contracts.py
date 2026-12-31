"""Immutable Run assembly inputs and the interfaces passed to Harness."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Literal

from lagrange_os.common.operation_evidence import DeviceCloseEvidence, DeviceStopEvidence
from lagrange_os.device_api.execution import DeviceProfile
from lagrange_os.extensions.contracts import ExtensionSnapshot, ExtensionType
from lagrange_os.harness.devices.contracts import DeviceCapabilityGrant, EntitySelector
from lagrange_os.harness.devices.interfaces import RuntimeDeviceBridge
from lagrange_os.harness.evaluation.contracts import EvaluatorBinding
from lagrange_os.harness.governance.guardrails import GuardrailPolicy
from lagrange_os.harness.governance.human_tasks import HumanTaskProvider
from lagrange_os.harness.hooks.contracts import CheckpointGate
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.loop.interfaces import AgentLoop
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
)
from lagrange_os.harness.operations.results import (
    ComputationScope,
    ExecutionScope,
    OperationResultReceipt,
)
from lagrange_os.harness.orchestration.sub_agents import DelegateRequest, SubAgentRegistry
from lagrange_os.harness.session.state_port import RunStatePort
from lagrange_os.harness.tools.interfaces import ToolRegistry
from lagrange_os.runtime.control import ConstructionTicket, RuntimeControl
from lagrange_os.world_state import ObservationSinkFactory, ScopedWorldStateReader


@dataclass(frozen=True)
class HarnessComponents:
    """Actual interfaces consumed by Harness; all mutations use the canonical fact port."""

    agent_loop: AgentLoop
    state_port: RunStatePort
    execution_scope: ExecutionScope
    dispatch_scope: Callable[[str], AbstractContextManager[bool]]
    computation_scope: ComputationScope
    planning_scope: Callable[[], AbstractContextManager[tuple[str, int, bool]]]
    resource_scope: Callable[[], AbstractContextManager[bool]]
    observation_scope: Callable[[], AbstractContextManager[bool]]
    terminal_read_scope: Callable[[int], AbstractContextManager[bool]]
    world_state_scope: tuple[str, str, int]
    sub_agent_registry: SubAgentRegistry
    sub_agent_source_extension_ids: Mapping[str, str]
    tool_source_extension_ids: Mapping[str, str]
    create_child_run: Callable[[DelegateRequest], str]
    tool_registry: ToolRegistry
    guardrail_policies: tuple[GuardrailPolicy, ...]
    human_task_provider: HumanTaskProvider | None
    diagnostics: RuntimeDiagnostics
    executable_device_ids: tuple[str, ...]
    runtime_device_bridge: RuntimeDeviceBridge | None
    extension_snapshot: ExtensionSnapshot
    world_state_reader: ScopedWorldStateReader
    create_observation_sink: ObservationSinkFactory
    entity_selector: EntitySelector
    evaluator_bindings: tuple[EvaluatorBinding, ...]
    evaluator_timeout_s: float
    control_operation: Callable[[AgentDecision, str], Mapping[str, object]]
    sync_wake: Callable[[], None]
    can_dispatch: Callable[[str], bool]
    notify_record_delivery: Callable[[str], None]
    prepare_execution_reports: Callable[[], bool]
    checkpoint_gate: CheckpointGate | None = None


@dataclass(frozen=True)
class _RunCompositionScope:
    """Original construction and explicit authority ports fixed by the Run start owner."""

    is_child: bool
    state_port: RunStatePort
    control: RuntimeControl
    construction: ConstructionTicket
    execution_scope: ExecutionScope
    dispatch_scope: Callable[[str], AbstractContextManager[bool]]
    computation_scope: ComputationScope
    planning_scope: Callable[[], AbstractContextManager[tuple[str, int, bool]]]
    resource_scope: Callable[[], AbstractContextManager[bool]]
    observation_scope: Callable[[], AbstractContextManager[bool]]
    terminal_read_scope: Callable[[int], AbstractContextManager[bool]]
    world_state_scope: tuple[str, str, int]
    entity_selector: EntitySelector
    control_operation: Callable[[AgentDecision, str], Mapping[str, object]]
    sync_wake: Callable[[], None]
    can_dispatch: Callable[[str], bool]
    notify_record_delivery: Callable[[str], None]
    prepare_execution_reports: Callable[[], bool]
    source_revisions: Callable[[str], tuple[tuple[str, int], ...]]
    runtime_revision: Callable[[], int]
    physical_guard: Callable[
        [tuple[tuple[str, int], ...], int | None], Callable[[Callable[[], bool]], bool]
    ]
    checkpoint_gate: CheckpointGate | None = None
    bind_device_operation: Callable[[OperationRef], None] | None = None
    accept_device_update: Callable[[OperationStatusUpdate], OperationResultReceipt] | None = None
    accept_device_stop: (
        Callable[[OperationRef, DeviceStopEvidence | DeviceCloseEvidence], OperationResultReceipt]
        | None
    ) = None
    read_device_record: Callable[[OperationRef], OperationRecord] | None = None
    device_operation_io_scope: (
        Callable[[OperationRef, Literal["read", "observation"]], AbstractContextManager[bool]]
        | None
    ) = None
    parent_tool_source_extension_ids: Mapping[str, str] | None = None
    parent_sub_agent_source_extension_ids: Mapping[str, str] | None = None
    agent_loop: AgentLoop | None = None
    child_loop_source_extension_id: str | None = None
    allowed_tool_names: tuple[str, ...] | None = None
    allowed_sub_agent_names: tuple[str, ...] | None = None
    device_grants: tuple[DeviceCapabilityGrant, ...] | None = None
    owning_root_run_id: str | None = None
    parent_device_bridge: RuntimeDeviceBridge | None = None


@dataclass(frozen=True)
class _CreatedExtensions:
    instances: Mapping[ExtensionType, tuple[object, ...]]
    by_id: Mapping[str, object]
    device_profiles: tuple[DeviceProfile, ...]


@dataclass(frozen=True)
class _DeviceComposition:
    run_id: str
    root_run_id: str
    grants: tuple[DeviceCapabilityGrant, ...]
    bridge: RuntimeDeviceBridge | None
    executable_device_ids: tuple[str, ...]


@dataclass(frozen=True)
class _EffectiveExtensions:
    agent_loop: AgentLoop
    guardrail_policies: tuple[GuardrailPolicy, ...]
    human_task_provider: HumanTaskProvider | None
    sub_agents: tuple[object, ...]
    tools: tuple[object, ...]
    sub_agent_source_ids: Mapping[str, str]
    tool_source_ids: Mapping[str, str]
    snapshot: ExtensionSnapshot
