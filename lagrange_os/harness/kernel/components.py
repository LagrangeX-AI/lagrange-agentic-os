"""Internal component protocols consumed by the Harness kernel."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from typing import Protocol

from lagrange_os.harness.devices.contracts import EntitySelector
from lagrange_os.harness.devices.interfaces import RuntimeDeviceBridge
from lagrange_os.harness.evaluation.contracts import EvaluatorBinding
from lagrange_os.harness.governance.guardrails import GuardrailPolicy
from lagrange_os.harness.governance.human_tasks import HumanTaskProvider
from lagrange_os.harness.hooks.contracts import CheckpointGate
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.loop.interfaces import AgentLoop
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.results import ComputationScope, ExecutionScope
from lagrange_os.harness.orchestration.sub_agents import DelegateRequest, SubAgentRegistry
from lagrange_os.harness.session.state_port import RunStatePort
from lagrange_os.harness.tools.interfaces import ToolRegistry
from lagrange_os.world_state import ObservationSinkFactory, ScopedWorldStateReader


class HarnessComponents(Protocol):
    """Narrow dependency surface consumed by the Harness kernel."""

    @property
    def checkpoint_gate(self) -> CheckpointGate | None:
        """Evaluate the current candidate at an optional execution checkpoint."""
        ...

    @property
    def planning_scope(self) -> Callable[[], AbstractContextManager[tuple[str, int, bool]]]:
        """Read current execution identity; every mutation and dispatch rechecks its own claim."""
        ...

    @property
    def observation_scope(self) -> Callable[[], AbstractContextManager[bool]]:
        """Retain an observation resource use independently of physical dispatch."""
        ...

    @property
    def world_state_scope(self) -> tuple[str, str, int]:
        """Return trusted root, Scene and original epoch even when reads fail."""
        ...

    @property
    def state_port(self) -> RunStatePort:
        """Access the single committed Run state owner."""
        ...

    @property
    def execution_scope(self) -> ExecutionScope:
        """Register invocation identity and yield final permission outside control locks."""
        ...

    @property
    def dispatch_scope(self) -> Callable[[str], AbstractContextManager[bool]]:
        """Reserve capacity before Action entry; a pending reservation preserves the Action."""
        ...

    @property
    def can_dispatch(self) -> Callable[[str], bool]:
        """Read current execution authority; capacity is acquired by dispatch_scope."""
        ...

    @property
    def control_operation(self) -> Callable[[AgentDecision, str], Mapping[str, object]]:
        """Control an original Operation through Runtime ownership and canonical arbitration."""
        ...

    @property
    def terminal_read_scope(self) -> Callable[[int], AbstractContextManager[bool]]:
        """Retain a cleanup-owned read after its bounded caller stops waiting."""
        ...

    @property
    def resource_scope(self) -> Callable[[], AbstractContextManager[bool]]:
        """Track context reads independently from physical stop admission."""
        ...

    @property
    def computation_scope(self) -> ComputationScope:
        """Retain the real model invocation until return, including after caller timeout."""
        ...

    @property
    def sync_wake(self) -> Callable[[], None]:
        """Reconcile the original admitted wake with its one-shot timer."""
        ...

    @property
    def agent_loop(self) -> AgentLoop: ...

    @property
    def evaluator_bindings(self) -> tuple[EvaluatorBinding, ...]:
        """Activated typed outcome routes with exact provider provenance."""
        ...

    @property
    def evaluator_timeout_s(self) -> float:
        """Trusted bound for one complete outcome assessment."""
        ...

    @property
    def tool_registry(self) -> ToolRegistry: ...

    @property
    def sub_agent_registry(self) -> SubAgentRegistry: ...

    @property
    def create_child_run(self) -> Callable[[DelegateRequest], str]: ...

    @property
    def guardrail_policies(self) -> tuple[GuardrailPolicy, ...]: ...

    @property
    def tool_source_extension_ids(self) -> Mapping[str, str]: ...

    @property
    def sub_agent_source_extension_ids(self) -> Mapping[str, str]: ...

    @property
    def executable_device_ids(self) -> tuple[str, ...]: ...

    @property
    def runtime_device_bridge(self) -> RuntimeDeviceBridge | None: ...

    @property
    def extension_snapshot(self) -> object: ...

    @property
    def diagnostics(self) -> RuntimeDiagnostics:
        """Return the shared Runtime-owned event bus."""

        ...

    @property
    def human_task_provider(self) -> HumanTaskProvider | None: ...

    @property
    def world_state_reader(self) -> ScopedWorldStateReader: ...

    @property
    def create_observation_sink(
        self,
    ) -> ObservationSinkFactory:
        """Create one sink that the current invocation must close."""
        ...

    @property
    def notify_record_delivery(self) -> Callable[[str], None]:
        """Notify delivery of committed originals without rebuilding or acknowledging them."""
        ...

    @property
    def prepare_execution_reports(self) -> Callable[[], bool]:
        """Read original delivery backlog to bound ordinary work admission."""
        ...

    @property
    def entity_selector(self) -> EntitySelector:
        """Confirm selection identity separately from local device permissions."""
        ...
