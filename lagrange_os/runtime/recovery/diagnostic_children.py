"""Settle expired grant-free diagnostic children without reopening their authority."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.time import now_iso
from lagrange_os.harness.loop.payloads import DelegatePayload
from lagrange_os.harness.orchestration.sub_agents import find_sub_agent_provider
from lagrange_os.harness.recovery.business import BusinessRecoveryContext
from lagrange_os.harness.session.decision_groups import DecisionGroup, decision_action_id
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunResult
from lagrange_os.runtime.runs.children import create_child_run
from lagrange_os.runtime.runs.cleanup import cleanup_budget, start_run_cleanup
from lagrange_os.runtime.runs.terminal import TerminalRequest

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def settle_expired_diagnostic_child(
    runtime: AgentRuntime, context: BusinessRecoveryContext, group: DecisionGroup
) -> None:
    """Retain a failed ending only after checking the original pending delegation.

    The parent keeps waiting until ordinary child cleanup reports that same
    Operation. Unknown results, active users and foreign/current scopes stay put.
    """
    if not _expired_group(runtime, context, group):
        return
    child_id = _pending_child(runtime, context.root_run_id, group)
    if child_id is None:
        return
    error = StructuredError(
        "runtime.business_diagnostics.generation_expired",
        "Diagnostic child authority expired before its software execution settled.",
        source="runtime",
    )
    original = TerminalRequest(
        RunResult(child_id, "failed", error=error, completed_at=now_iso()), error.message
    )
    assert group.control_generation is not None
    if runtime._control.retain_expired_diagnostic_request(
        child_id,
        root_run_id=context.root_run_id,
        admitted_generation=group.control_generation,
        current_generation=context.control_generation,
        original=original,
        reason=error.message,
    ):
        cleanup_budget(runtime, child_id)
        start_run_cleanup(runtime, child_id)


def _expired_group(
    runtime: AgentRuntime, context: BusinessRecoveryContext, group: DecisionGroup
) -> bool:
    return not (
        context.scene_id != runtime.scene_scope.scene_id
        or context.scene_epoch != runtime.scene_scope.scene_epoch
        or context.diagnostic_group != group
        or group.root_run_id != context.root_run_id
        or group.control_generation is None
        or not 0 < group.control_generation < context.control_generation
        or len(group.effective_decisions) != 1
        or len(group.results) != 1
        or not group.governance_approved
        or group.dispatch_started != (0,)
        or runtime._state_port.read_group(context.root_run_id, group.group_id) != group
    )


def _pending_child(runtime: AgentRuntime, root_id: str, group: DecisionGroup) -> str | None:
    decision, result = group.effective_decisions[0], group.results[0]
    operation = result.operation
    if (
        decision.kind != "delegate"
        or result.kind != "delegate"
        or result.decision_index != 0
        or result.status != "pending"
        or operation is None
        or operation.kind != "delegation"
        or operation.run_id != root_id
        or operation.target_id != operation.operation_id
        or operation.decision_group_id != group.group_id
        or operation.decision_index != 0
    ):
        return None
    payload = decision.require_payload(DelegatePayload)
    provider = find_sub_agent_provider(
        runtime._components[root_id].sub_agent_registry.list(), payload.sub_agent
    )
    if (
        payload.grants
        or provider is None
        or provider.spec.execution_role != "business_diagnostics"
        or provider.spec.required_devices
    ):
        return None
    child_id = operation.operation_id
    local = runtime._control.find_snapshot(child_id)
    if local is None or local.root_run_id != root_id:
        return None
    record = runtime._state_port.read_operation(root_id, child_id)
    if record is None or record.ref != operation or record.ref.status != "pending":
        return None
    registration = runtime._state_port.read_registration(child_id)
    request = registration.delegate
    if (
        request is None
        or request.parent_run_id != root_id
        or request.child_run_id != child_id
        or request.trigger_action_id != decision_action_id(group.group_id, 0)
        or request.grants
        or create_child_run(runtime, request) != child_id
    ):
        return None
    facts = runtime._state_port.read_facts(child_id)
    if (
        facts.header.status in TERMINAL_RUN_STATUSES
        or facts.header.parent_run_id != root_id
        or facts.header.trigger_action_id != request.trigger_action_id
        or runtime._state_port.read_unresolved_operation_refs(child_id)
    ):
        return None
    return child_id
