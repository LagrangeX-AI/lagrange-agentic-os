"""Accept App inferences over original restricted device-query facts, without human authority."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Literal, cast

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.operation_evidence import OperationSourceEvidence
from lagrange_os.common.serialization import from_json_dict, to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    effect_status_eligible,
    operation_effect_verification_digest,
)
from lagrange_os.harness.operations.effect_verification import (
    AppDeviceEffectInference,
    DeviceEffectInferenceContext,
)
from lagrange_os.harness.orchestration.sub_agents import find_sub_agent_provider
from lagrange_os.harness.session.decision_groups import DecisionGroup, decision_action_id
from lagrange_os.harness.session.facts import ApplyAppDeviceEffectInference, RunChanges
from lagrange_os.harness.tools.device_queries import DeviceQueryContext, DeviceQueryRequest
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.runs.state._recovery_reads import is_in_canonical_scope

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def _denied(message: str) -> RuntimeContractError:
    return RuntimeContractError("recovery.effect_inference.rejected", message)


def device_effect_inference_context(
    runtime: AgentRuntime, root_run_id: str, target_run_id: str, target_operation_id: str
) -> DeviceEffectInferenceContext:
    """Read original result and dispatch evidence without submitting or granting work.

    Contained and recovered roots are eligible; missing, stale or closing sources
    raise RuntimeContractError. Submit must revalidate this detached snapshot.
    """
    root = runtime._control.find_snapshot(root_run_id)
    if (
        root is None
        or root.root_run_id != root_run_id
        or root.closing
        or root.ending_requested
        or root.terminal is not None
        or runtime._control.is_closing
        or not is_in_canonical_scope(runtime._state_port, target_run_id, root_run_id)
    ):
        raise _denied("An active original root and canonical target are required.")
    target = runtime._state_port.read_operation(target_run_id, target_operation_id)
    if (
        target is None
        or target.ref.kind != "device"
        or target.ref.device_id is None
        or not effect_status_eligible(target)
        or target.outcome != "unknown"
        or target.source_evidence is None
        or target.source_evidence.terminal_confirmed is not True
        or target.verified_effect is not None
        or target.ref.decision_group_id is None
        or target.ref.decision_index is None
    ):
        raise _denied("A confirmed original device terminal with an unknown effect is required.")
    revision = runtime._control.incoming.original_fence_revision(
        target_run_id, target_operation_id, target.ref.dispatch_epoch
    )
    return DeviceEffectInferenceContext(
        root_run_id,
        target_run_id,
        target_operation_id,
        decision_action_id(target.ref.decision_group_id, target.ref.decision_index),
        operation_effect_verification_digest(target),
        root.generation,
        revision,
    )


def read_device_effect_inference(
    runtime: AgentRuntime, root_run_id: str, target_run_id: str, target_operation_id: str
) -> AppDeviceEffectInference | None:
    """Read only the exact target's accepted proof, including after retirement.

    None is snapshot absence, never rejection evidence for an uncertain submit.
    Scope conflicts raise RuntimeContractError; storage failures propagate.
    """
    if not is_in_canonical_scope(runtime._state_port, target_run_id, root_run_id):
        raise _denied("Target belongs to another original root.")
    target = runtime._state_port.read_operation(target_run_id, target_operation_id)
    proof = target.app_effect_inference if target is not None else None
    if proof is not None and proof.root_run_id != root_run_id:
        raise _denied("Accepted inference belongs to another root.")
    return proof


def submit_device_effect_inference(
    runtime: AgentRuntime,
    root_run_id: str,
    target_run_id: str,
    target_operation_id: str,
    *,
    target_action_id: str,
    query_run_id: str,
    query_digest: str,
    inference_digest: str,
    outcome: Literal["completed", "not_completed"],
    expected_generation: int,
    expected_fence_revision: int,
) -> AppDeviceEffectInference:
    """Submit one App inference; exact duplicates retain the accepted original identity.

    Hash to_json_dict(runtime.result(query_run_id)) for query_digest. Conflicts
    reject without overwrite; ambiguous storage outcomes propagate for readback.
    """
    identity: dict[str, object] = dict(
        root_run_id=root_run_id,
        target_run_id=target_run_id,
        target_operation_id=target_operation_id,
        target_action_id=target_action_id,
        query_run_id=query_run_id,
        query_digest=query_digest,
        inference_digest=inference_digest,
        outcome=outcome,
        generation=expected_generation,
        fence_revision=expected_fence_revision,
    )
    if type(expected_generation) is not int or type(expected_fence_revision) is not int:
        raise ValueError("Generation and fence revision must be exact integers.")
    return runtime._state_port._writer.call(
        target_run_id, partial(_submit_original, runtime, identity)
    )


def _submit_original(
    runtime: AgentRuntime, identity: dict[str, object]
) -> AppDeviceEffectInference:
    from lagrange_os.runtime.operations.status_updates import publish_received_commit

    root_id = str(identity["root_run_id"])
    run_id, operation_id = str(identity["target_run_id"]), str(identity["target_operation_id"])
    existing = read_device_effect_inference(runtime, root_id, run_id, operation_id)
    if existing is not None:
        if any(getattr(existing, name) != value for name, value in identity.items()):
            raise _denied("A different inference already owns this original target.")
        return existing
    context = device_effect_inference_context(runtime, root_id, run_id, operation_id)
    if (
        identity["generation"] != context.generation
        or identity["fence_revision"] != context.fence_revision
        or identity["target_action_id"] != context.target_action_id
    ):
        raise _denied("Original Action, generation or dispatch stamp differs.")
    target = runtime._state_port.read_operation(run_id, operation_id)
    assert target is not None
    if identity["outcome"] not in target.ref.effect_options:
        raise _denied("Inference outcome is outside the original effect scope.")
    query = _read_query(
        runtime, context, str(identity["query_run_id"]), str(identity["query_digest"])
    )
    assert query.source_evidence is not None
    proof = AppDeviceEffectInference(
        inference_id="app_effect_inference:"
        + stable_json_hash(
            {
                **identity,
                "target_digest": context.target_digest,
                "query_record_digest": stable_json_hash(to_json_dict(query)),
            }
        ),
        root_run_id=root_id,
        target_run_id=run_id,
        target_operation_id=operation_id,
        target_action_id=context.target_action_id,
        target_digest=context.target_digest,
        query_run_id=query.ref.run_id,
        query_operation_id=query.ref.operation_id,
        query_action_id=_action(query),
        query_digest=str(identity["query_digest"]),
        query_record_digest=stable_json_hash(to_json_dict(query)),
        query_source=query.source_evidence,
        inference_digest=str(identity["inference_digest"]),
        outcome=cast(Literal["completed", "not_completed"], identity["outcome"]),
        generation=context.generation,
        fence_revision=context.fence_revision,
        verified_at=now_iso(),
    )
    mutation = runtime._state_port.apply(
        run_id, RunChanges((ApplyAppDeviceEffectInference(target.ref, proof),), now_iso())
    )
    publish_received_commit(runtime, mutation)
    runtime._recovery.submit(root_id)
    return proof


def _action(record: OperationRecord) -> str:
    if record.ref.decision_group_id is None or record.ref.decision_index is None:
        raise _denied("Original query Action is absent.")
    return decision_action_id(record.ref.decision_group_id, record.ref.decision_index)


def _read_query(
    runtime: AgentRuntime, context: DeviceEffectInferenceContext, query_id: str, digest: str
) -> OperationRecord:
    port = runtime._state_port
    if query_id == context.root_run_id or not is_in_canonical_scope(
        port, query_id, context.root_run_id
    ):
        raise _denied("A canonical query child of this root is required.")
    result = runtime.result(query_id)
    if result.status != "succeeded" or stable_json_hash(to_json_dict(result)) != digest:
        raise _denied("Original query result is not successful or its digest differs.")
    candidates = []
    for record in port.read_operations(query_id):
        envelope = record.result.get("device_query")
        request = envelope.get("request") if isinstance(envelope, Mapping) else None
        if (
            isinstance(request, Mapping)
            and isinstance(envelope, Mapping)
            and envelope.get("parameters") == {"source_operation_id": context.target_operation_id}
            and (
                request.get("root_run_id"),
                request.get("source_run_id"),
                request.get("source_operation_id"),
            )
            == (context.root_run_id, context.target_run_id, context.target_operation_id)
        ):
            candidates.append(record)
    if len(candidates) != 1:
        raise _denied("Original query source is absent or ambiguous.")
    record = candidates[0]
    if (
        record.ref.kind != "tool"
        or record.ref.status != "succeeded"
        or record.software_invocation_exited is not True
        or record.source_evidence is None
        or record.source_evidence.terminal_confirmed is not True
        or record.ref.decision_group_id is None
        or record.ref.decision_index is None
        or record.device_query_read_digest is None
        or record.device_query_read_digest
        != stable_json_hash({"device_query": record.result["device_query"]})
    ):
        raise _denied("The actual read-only query Tool has not settled.")
    group = port.read_group(query_id, record.ref.decision_group_id)
    if group is None:
        raise _denied("Canonical query Action is unavailable.")
    decision = group.effective_decisions[record.ref.decision_index]
    payload = decision.payload_mapping()
    arguments = payload.get("arguments")
    if (
        decision.kind != "tool_call"
        or not isinstance(arguments, Mapping)
        or not any(
            tool.spec.name == payload.get("tool_name") == record.ref.operation_name
            and tool.spec.device_query
            and tool.spec.invocation_mode == "read_only"
            and tool.spec.result_mode == "async"
            for tool in runtime._components[context.root_run_id].tool_registry.list()
        )
    ):
        raise _denied("Original Tool does not declare the fixed read-only query contract.")
    request = DeviceQueryRequest.from_payload(arguments)
    raw = record.result["device_query"]
    if not isinstance(raw, Mapping):
        raise _denied("Canonical query envelope is malformed.")
    target = port.read_operation(context.target_run_id, context.target_operation_id)
    assert target is not None
    execution, result_body = raw.get("execution"), raw.get("result")
    if (
        (request.root_run_id, request.source_run_id, request.source_operation_id)
        != (context.root_run_id, context.target_run_id, context.target_operation_id)
        or (request.scene_id, request.scene_epoch)
        != (runtime.scene_scope.scene_id, runtime.scene_scope.scene_epoch)
        or request.control_generation > context.generation
        or raw.get("request") != to_json_dict(request)
        or raw.get("device_id") != target.ref.device_id
        or not isinstance(execution, Mapping)
        or not isinstance(result_body, Mapping)
        or dict(execution)
        != dict(
            root_run_id=context.root_run_id,
            run_id=query_id,
            action_id=_action(record),
            operation_id=record.ref.operation_id,
            dispatch_epoch=target.ref.dispatch_epoch,
        )
        or result_body.get("operation_id") != record.ref.operation_id
        or result_body.get("state") != "succeeded"
        or result_body.get("outcome") != "complete"
    ):
        raise _denied("Query envelope does not bind the original device source and dispatch.")
    source = result_body.get("source_evidence")
    if (
        not isinstance(source, Mapping)
        or source.get("no_physical_effect") is not True
        or replace(from_json_dict(dict(source), OperationSourceEvidence), stop_confirmed=None)
        != record.source_evidence
    ):
        raise _denied("Query original source evidence differs from its canonical Tool result.")
    _ancestry(runtime, request, query_id, group)
    return record


def _ancestry(
    runtime: AgentRuntime, query: DeviceQueryRequest, run_id: str, group: DecisionGroup
) -> None:
    port = runtime._state_port
    ordinary = True
    for _ in range(runtime._scene_profile.max_child_run_depth + 1):
        if (
            group.root_run_id != query.root_run_id
            or not group.governance_approved
            or group.control_generation != query.control_generation
        ):
            raise _denied("Query canonical ancestry has conflicting admission.")
        if run_id == query.root_run_id:
            if ordinary:
                return
            proposal = (
                port.read_proposal(run_id, group.iteration_id) if group.iteration_id else None
            )
            actual = proposal.actual_input if proposal is not None else None
            source = (
                actual.get("business_recovery_context") if isinstance(actual, Mapping) else None
            )
            if (
                proposal is None
                or proposal.status != "accepted"
                or proposal.group_id != group.group_id
                or not isinstance(source, Mapping)
                or source.get("root_run_id") != query.root_run_id
                or source.get("control_generation") != query.control_generation
            ):
                raise _denied("No original diagnostic source admission was retained.")
            return
        registration = port.read_registration(run_id)
        delegate = registration.delegate
        if (
            delegate is None
            or delegate.grants
            or delegate.child_run_id != run_id
            or registration.header.parent_run_id != delegate.parent_run_id
            or registration.header.trigger_action_id != delegate.trigger_action_id
        ):
            raise _denied("Original query delegation is absent or carried physical grants.")
        provider = find_sub_agent_provider(
            runtime._components[query.root_run_id].sub_agent_registry.list(), delegate.sub_agent
        )
        if (
            provider is None
            or provider.spec.execution_role != "business_diagnostics"
            or provider.spec.required_devices
        ):
            raise _denied("Original query child is not a grant-free diagnostic provider.")
        raw_source = delegate.inputs.get("device_query_source")
        if isinstance(raw_source, Mapping):
            source = from_json_dict(dict(raw_source), DeviceQueryContext)
            target = port.read_operation(query.source_run_id, query.source_operation_id)
            if (
                source.root_run_id != query.root_run_id
                or (source.scene_id, source.scene_epoch, source.control_generation)
                != (query.scene_id, query.scene_epoch, query.control_generation)
                or target is None
                or operation_effect_verification_digest(source.original_operation)
                != operation_effect_verification_digest(target)
            ):
                raise _denied("Ordinary query delegation retained another original source.")
        else:
            ordinary = False
        parent = port.read_operation(delegate.parent_run_id, run_id)
        if (
            parent is None
            or _action(parent) != delegate.trigger_action_id
            or parent.ref.decision_group_id is None
        ):
            raise _denied("Original query delegation Action differs.")
        parent_group = port.read_group(delegate.parent_run_id, parent.ref.decision_group_id)
        if parent_group is None or parent.ref.decision_index not in parent_group.dispatch_started:
            raise _denied("Original query delegation was not actually dispatched.")
        group = parent_group
        run_id = delegate.parent_run_id
    raise _denied("Query ancestry exceeds the admitted depth.")
