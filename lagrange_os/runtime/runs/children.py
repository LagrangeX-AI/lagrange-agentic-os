"""Canonical parent/trigger intake and once-only child construction and execution handoff."""

from __future__ import annotations

from datetime import timedelta
from functools import partial
from typing import TYPE_CHECKING

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.common.time import format_iso, now, now_iso
from lagrange_os.extensions.interfaces import ExtensionResourceOwner
from lagrange_os.harness.orchestration.sub_agents import (
    DelegateRequest,
    SubAgentProvider,
    SubAgentRuntimeDeps,
    find_sub_agent_provider,
)
from lagrange_os.harness.session.decision_groups import decision_action_id
from lagrange_os.harness.session.execution_budget import earliest_deadline, effective_soft_deadline
from lagrange_os.harness.session.facts import InitializeExecutionBudget, RunChanges, RunFactSlice
from lagrange_os.harness.session.run import RunHandle, RunResult, RunSpec
from lagrange_os.harness.session.state_port import RunRevisionConflict
from lagrange_os.runtime.composition.proposal_feedback import ScopedProposalFeedbackReader
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.contracts.execution import RunRegistrationPending
from lagrange_os.runtime.control import ConstructionTicket
from lagrange_os.runtime.external_calls import external_call
from lagrange_os.runtime.runs.cleanup import cleanup_budget, request_run_cleanup, start_run_cleanup
from lagrange_os.runtime.runs.start import _RunInitialization, make_registration, read_run_handle
from lagrange_os.runtime.runs.terminal import TerminalRequest
from lagrange_os.runtime.runs.wake import project_deadlines, sync_wake
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def create_child_run(runtime: AgentRuntime, request: DelegateRequest) -> str:
    """Acknowledge the governed request already committed with its parent dispatch."""
    port = runtime._state_port
    operation = port.read_operation(request.parent_run_id, request.child_run_id)
    if operation is None or operation.ref.kind != "delegation":
        raise RuntimeContractError(
            "runtime.delegate.origin_missing", "Child has no original delegation Operation."
        )
    ref = operation.ref
    if (
        ref.target_id != request.child_run_id
        or ref.decision_group_id is None
        or ref.decision_index is None
    ):
        raise RuntimeContractError("runtime.delegate.origin_conflict", "Child identity changed.")
    group = port.read_group(request.parent_run_id, ref.decision_group_id)
    if (
        group is None
        or decision_action_id(group.group_id, ref.decision_index) != request.trigger_action_id
    ):
        raise RuntimeContractError("runtime.delegate.origin_conflict", "Child trigger changed.")
    decision = group.effective_decisions[ref.decision_index]
    values = to_json_dict(request)
    expected = {key: values[key] for key in ("sub_agent", "goal", "inputs", "grants")}
    payload = decision.payload_mapping()
    if (
        decision.kind != "delegate"
        or stable_json_hash({key: payload.get(key) for key in expected})
        != stable_json_hash(expected)
        or decision.timeout_s != request.timeout_s
    ):
        raise RuntimeContractError("runtime.delegate.request_conflict", "Child request changed.")
    return request.child_run_id


def register_spawned_child(runtime: AgentRuntime, request: DelegateRequest) -> None:
    """Idempotently confirm the unique original child before its entry into Control."""
    port = runtime._state_port
    child_id = request.child_run_id
    if not port._writer.owns(child_id):
        port._writer.call(child_id, partial(register_spawned_child, runtime, request))
        return
    pending = runtime._control.spawns.pending_registration(request.parent_run_id, child_id)
    if pending is not None:
        # A timed-out writer leaves an unresolved submission. A negative lookup alone
        # cannot prevent it from committing later, even after cancellation.
        assert isinstance(pending, storage.StorageCommit)
        with port._query_use(child_id):
            result = port._resolve_write(pending, partial(port._known_outcome, pending))
        if result.status != "committed":
            runtime._control.spawns.finish_registration(request.parent_run_id, child_id, pending)
            pending = None
    previous = port._read(
        request.parent_run_id, storage.ReadChildByTrigger(request.trigger_action_id)
    ).value
    if previous is not None:
        if not isinstance(previous, storage.RunRegistration) or previous.delegate != request:
            raise RuntimeContractError(
                "runtime.delegate.identity_conflict",
                "Original Action already has a different child.",
            )
        if runtime._control.find_snapshot(child_id) is None:
            facts = port.read_inbox_facts(child_id, storage.ReadRunFacts().reads)
            if facts.header.status == "created":
                runtime._control.register_run(
                    child_id, request.parent_run_id, stored=True, execution_admitted=False
                )
        if pending is not None:
            runtime._control.spawns.finish_registration(request.parent_run_id, child_id, pending)
        return
    if pending is not None:
        raise storage.StorageError("missing_run", "Confirmed child registration is unavailable.")
    profile = runtime._scene_profile
    provider = _require_sub_agent_provider(runtime, request)
    registration = make_registration(
        runtime,
        None,
        child_id,
        parent_run_id=request.parent_run_id,
        trigger_action_id=request.trigger_action_id,
        max_iterations=min(
            profile.max_iterations, provider.spec.max_iterations or profile.max_iterations
        ),
        delegate=request,
    )
    port.register(registration)


def admit_diagnostic_child(runtime: AgentRuntime, request: DelegateRequest) -> bool:
    """Adopt the exact diagnostic trigger, or hand its expired intake to cleanup."""
    provider = _require_sub_agent_provider(runtime, request)
    if provider.spec.execution_role != "business_diagnostics":
        return True
    if request.grants or provider.spec.required_devices:
        raise RuntimeContractError(
            "runtime.business_diagnostics.grants_forbidden", "Diagnostics cannot carry grants."
        )
    ref = runtime._state_port.read_operation(request.parent_run_id, request.child_run_id)
    if ref is None or ref.ref.decision_group_id is None:
        raise ValueError("Diagnostic child requires its original delegation.")
    group = runtime._state_port.read_group(request.parent_run_id, ref.ref.decision_group_id)
    if group is None or group.control_generation is None or group.root_run_id is None:
        raise ValueError("Diagnostic child requires its original control identity.")
    create_child_run(runtime, request)
    try:
        if not (
            runtime._control.is_diagnostic_run(request.parent_run_id)
            or runtime._control.diagnostic_action_permitted(
                request.parent_run_id, request.trigger_action_id
            )
        ):
            if runtime._control.execution_permitted(request.parent_run_id):
                return True
            raise ValueError("Diagnostic child has no restricted parent admission.")
        runtime._control.admit_diagnostic_run(
            request.child_run_id, group.root_run_id, group.control_generation
        )
    except ValueError:
        if not _settle_expired_diagnostic_intake(
            runtime, request.child_run_id, group.root_run_id, group.control_generation
        ):
            raise
        return False
    return True


def _settle_expired_diagnostic_intake(
    runtime: AgentRuntime, child_id: str, root_id: str, generation: int
) -> bool:
    error = StructuredError(
        "runtime.business_diagnostics.generation_expired",
        "Diagnostic child authority expired before its admission.",
        source="runtime",
    )
    original = TerminalRequest(
        RunResult(child_id, "failed", error=error, completed_at=now_iso()), error.message
    )
    if not runtime._control.retain_rejected_diagnostic_request(
        child_id,
        root_run_id=root_id,
        requested_generation=generation,
        original=original,
        reason=error.message,
    ):
        return False
    cleanup_budget(runtime, child_id)
    start_run_cleanup(runtime, child_id)
    return True


def verify_child_admission(runtime: AgentRuntime, request: DelegateRequest) -> None:
    """Validate finite lineage and provider identity without calling criteria or factories."""
    if run_depth(runtime, request.parent_run_id) >= runtime._scene_profile.max_child_run_depth:
        raise RuntimeContractError(
            "runtime.delegate.depth_exceeded", "Child depth exceeds the accepted profile."
        )
    _require_sub_agent_provider(runtime, request)


def derive_child_spec(runtime: AgentRuntime, registration: storage.RunRegistration) -> RunSpec:
    """Save the provider's one trusted criterion result after confirmed registration."""
    request = registration.delegate
    assert request is not None
    port = runtime._state_port
    saved = port._read(
        request.child_run_id,
        storage.ReadOriginal(storage.OriginalRef("child-spec", 1, request.child_run_id)),
    ).value
    if isinstance(saved, storage.OriginalRecord) and isinstance(saved.payload, RunSpec):
        return saved.payload
    provider = _require_sub_agent_provider(runtime, request)
    with external_call("runtime.delegate.criteria_failed"):
        criteria = provider.create_outcome_criteria(request)
    spec = RunSpec(request.goal, registration.header.profile, criteria, request.inputs)
    while True:
        try:
            port.publish_child_spec(request.child_run_id, spec)
        except RunRevisionConflict:
            continue
        return spec


def _require_sub_agent_provider(
    runtime: AgentRuntime, request: DelegateRequest
) -> SubAgentProvider:
    provider = find_sub_agent_provider(
        runtime._components[request.parent_run_id].sub_agent_registry.list(), request.sub_agent
    )
    if provider is None:
        raise RuntimeContractError(
            "runtime.delegate.target_unavailable",
            "Original parent has no such admitted SubAgent provider.",
        )
    return provider


def child_initialization(
    runtime: AgentRuntime,
    request: DelegateRequest,
    spec: RunSpec,
    construction: ConstructionTicket,
) -> _RunInitialization:
    """Create the child loop under the same entered factory used by CompositionRoot."""
    provider = _require_sub_agent_provider(runtime, request)
    parent = runtime._components[request.parent_run_id]
    source_id = parent.sub_agent_source_extension_ids.get(request.sub_agent)
    if source_id is None:
        raise RuntimeContractError(
            "runtime.delegate.target_unavailable", "Child loop source activation is unavailable."
        )
    capabilities = next(
        entry.required_runtime_capabilities
        for entry in parent.extension_snapshot.entries
        if entry.id == source_id
    )
    dependencies = SubAgentRuntimeDeps(
        resources=runtime._extension_resources.registrar(
            ExtensionResourceOwner("run", request.child_run_id),
            source_id,
            construction=construction,
        ),
        run_id=request.child_run_id,
        proposal_feedback=ScopedProposalFeedbackReader(runtime._state_port, request.child_run_id)
        if "proposal_feedback" in capabilities
        else None,
    )
    with external_call("runtime.extension.child_create_failed"):
        loop = provider.create_agent_loop(spec, dependencies)
        allowed_tools = provider.spec.allowed_tools
        allowed_sub_agents = provider.spec.allowed_sub_agents
    if provider.spec.execution_role == "business_diagnostics":
        from lagrange_os.runtime.recovery.business import DiagnosticLoop

        loop = DiagnosticLoop(runtime, request.child_run_id, loop)
    if not callable(getattr(loop, "next", None)):
        raise RuntimeContractError(
            "runtime.extension.invalid_instance", "Child provider did not return an AgentLoop."
        )
    return _RunInitialization(
        request.child_run_id,
        request.parent_run_id,
        loop,
        source_id,
        allowed_tools,
        allowed_sub_agents,
        request.grants,
    )


def start_child_timeout(runtime: AgentRuntime, request: DelegateRequest) -> None:
    """Fix the original soft child budget and independent delegate limit."""
    run_id = request.child_run_id
    port = runtime._state_port
    sampled = now()
    parent = port.read_facts(request.parent_run_id).header
    paused_total, budget_version = port.root_budget(parent)
    timeout_s = request.timeout_s
    hard = earliest_deadline(
        parent.hard_delegate_deadline_at,
        format_iso(sampled + timedelta(seconds=timeout_s)) if timeout_s is not None else None,
    )

    def initialize() -> RunFactSlice | None:
        # The background binding receipt can advance this child's revision during startup.
        facts = port.read_facts(run_id)
        if facts.header.status != "created" or facts.header.execution_deadline_at is not None:
            return None
        limit = min(
            runtime._scene_profile.default_child_timeout_s, facts.header.controls.max_duration_s
        )
        soft = earliest_deadline(
            effective_soft_deadline(parent, paused_total),
            format_iso(sampled + timedelta(seconds=limit)),
        )
        assert soft is not None
        change = InitializeExecutionBudget(soft, hard, paused_total)
        return port._apply(
            run_id,
            RunChanges((change,), format_iso(sampled)),
            expected_revision=facts.revision,
            capture=False,
            loaded_facts=facts,
        ).after_facts

    updated_facts = port._writer.call(run_id, initialize)
    if updated_facts is None:
        return
    local = runtime._control.snapshot(run_id)
    project_deadlines(
        runtime,
        updated_facts,
        generation=local.generation,
        root_budget=(paused_total, budget_version) if runtime._control.hooks else (0.0, 0),
    )


def cancel_child_timeout(runtime: AgentRuntime, run_id: str) -> None:
    """Reconcile the canonical timer after terminal facts; no private child timer registry."""
    sync_wake(runtime, run_id)


def timeout_child(runtime: AgentRuntime, run_id: str) -> None:
    """Request terminal cleanup for the original cooperative deadline."""
    request_run_cleanup(
        runtime,
        run_id,
        candidate=RunResult(
            run_id,
            "failed",
            error=StructuredError(
                "runtime.child_timeout",
                "Child exceeded its cooperative deadline.",
                source="runtime",
            ),
            completed_at=now_iso(),
        ),
        reason="child timeout",
    )


def list_child_runs(runtime: AgentRuntime, parent_run_id: str) -> tuple[RunHandle, ...]:
    """List direct children with an activation handle available."""
    handles = []
    for child in runtime._state_port.child_run_ids(parent_run_id):
        try:
            handles.append(read_run_handle(runtime, child))
        except RunRegistrationPending:
            continue
        except RuntimeContractError as error:
            if error.code != "runtime.run.start_rejected":
                raise
    return tuple(handles)


def get_parent_run(runtime: AgentRuntime, child_run_id: str) -> RunHandle | None:
    """Read immutable canonical parentage and project the actual parent handle."""
    parent = runtime._state_port.require_parent_run_id(child_run_id)
    return None if parent is None else read_run_handle(runtime, parent)


def run_depth(runtime: AgentRuntime, run_id: str) -> int:
    """Count immutable parent edges from a depth-zero root, rejecting a corrupt cycle."""
    depth, visited = 0, {run_id}
    current = runtime._state_port.require_parent_run_id(run_id)
    while current is not None:
        if current in visited:
            raise RuntimeContractError(
                "runtime.run.lineage_cycle", "Canonical Run lineage contains a cycle."
            )
        visited.add(current)
        depth += 1
        current = runtime._state_port.require_parent_run_id(current)
    return depth
