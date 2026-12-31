"""Shared Run-scoped services for the Harness progression stages."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass

from lagrange_os.harness.context.builder import ContextBuilder
from lagrange_os.harness.devices.interfaces import RuntimeDeviceBridge
from lagrange_os.harness.kernel.components import HarnessComponents
from lagrange_os.harness.kernel.decision_group_runner import DecisionGroupRunner
from lagrange_os.harness.kernel.evaluation import EvaluationEngine
from lagrange_os.harness.kernel.execution import ExecutionEngine
from lagrange_os.harness.kernel.governance.engine import GuardrailEngine
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.session.state_port import RunStatePort


@dataclass(frozen=True)
class RunLoopServices:
    """Run-scoped collaborators shared by context, proposal and execution stages."""

    diagnostics: RuntimeDiagnostics
    context_builder: ContextBuilder
    guardrails: GuardrailEngine
    group_runner: DecisionGroupRunner
    evaluation: EvaluationEngine
    notify_record_delivery: Callable[[str], None]
    runtime_device_bridge: RuntimeDeviceBridge | None
    state_port: RunStatePort
    planning_scope: Callable[[], AbstractContextManager[tuple[str, int, bool]]]


def create_run_loop_services(components: HarnessComponents) -> RunLoopServices:
    """Bind the existing stage engines to one Runtime-owned component set."""
    diagnostics = components.diagnostics
    execution = ExecutionEngine(components, diagnostics)
    return RunLoopServices(
        diagnostics=diagnostics,
        context_builder=ContextBuilder(components),
        guardrails=GuardrailEngine(components, diagnostics),
        group_runner=DecisionGroupRunner(execution),
        evaluation=EvaluationEngine(components),
        notify_record_delivery=components.notify_record_delivery,
        runtime_device_bridge=components.runtime_device_bridge,
        state_port=components.state_port,
        planning_scope=components.planning_scope,
    )
