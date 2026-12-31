"""Validate original invocation associations without issuing any execution permission."""

from collections.abc import Mapping

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.harness.loop.proposal import proposal_action_digest
from lagrange_os.harness.session.facts import RunFactChanges, RunFactSlice, RunReadSet
from lagrange_os.runtime.control.errors import InvocationAdmissionSealed
from lagrange_os.runtime.storage.contracts import DispatchIntent


def dispatch_reads(intent: DispatchIntent, seed: RunFactSlice | None) -> RunReadSet:
    """Read the admitted Action and the indexes needed to settle its device return."""
    groups = (_action_identity(intent.action_id)[0],) if intent.action_id is not None else ()
    iteration = intent.effective_request.get("correlation_id")
    proposals: tuple[str, ...] = ()
    if intent.purpose == "guardrail_approval":
        if not isinstance(iteration, str) or not iteration:
            raise ValueError("Approval dispatch requires the original iteration.")
        proposals = (iteration,)
    # A device return can advance planning once. Read its actual index alongside
    # the dispatch facts. A competing write invalidates this progression's seed.
    revisions: tuple[int, ...] = ()
    if (
        intent.purpose == "action"
        and intent.device_id is not None
        and seed is not None
        and seed.revision == intent.source_revision
    ):
        revisions = (seed.header.planning_input_revision + 1,)
    return RunReadSet(
        group_ids=groups,
        proposal_revisions=revisions,
        operation_ids=(intent.operation_id,) if intent.operation_id else (),
        proposal_ids=proposals,
    )


def validate_dispatch(facts: RunFactSlice, changes: RunFactChanges, intent: DispatchIntent) -> None:
    """Keep the original request, Action and physical binding in one candidate version."""
    if intent.source_revision != facts.revision:
        raise ValueError("Dispatch intent source version differs from its original fact read.")
    if intent.purpose != "action":
        _validate_task_dispatch(facts, changes, intent)
        return
    assert intent.action_id is not None
    group_id, index = _action_identity(intent.action_id)
    group = next(
        (item for item in changes.groups if item.group_id == group_id), facts.groups[group_id]
    )
    if group is None or index >= len(group.effective_decisions):
        raise ValueError("Dispatch intent must name an admitted Action.")
    if index not in group.dispatch_started:
        raise ValueError("Dispatch intent requires its original Action claim.")
    if (
        group.control_generation is not None
        and group.control_generation != intent.control_generation
    ):
        raise InvocationAdmissionSealed("Original Action control generation is no longer current.")
    decision = group.effective_decisions[index]
    expected = {"parameters": decision.payload_mapping(), "timeout_s": decision.timeout_s}
    if stable_json_hash(intent.effective_request) != stable_json_hash(expected):
        raise ValueError("Dispatch intent differs from the governed effective request.")
    if intent.operation_id is None:
        if intent.device_id is not None:
            raise ValueError("Physical dispatch requires its original Operation identity.")
        return
    operation = next(
        (item for item in changes.operations if item.ref.operation_id == intent.operation_id),
        facts.operations[intent.operation_id],
    )
    owner = (group_id, index)
    if decision.kind in {"query_operation", "cancel_operation"}:
        target = decision.payload_mapping().get("target_action_id")
        if not isinstance(target, str):
            raise ValueError("Control Action requires its original target Action.")
        owner = _action_identity(target)
    if operation is None or (
        operation.ref.run_id,
        operation.ref.decision_group_id,
        operation.ref.decision_index,
        operation.ref.device_id,
        operation.ref.dispatch_epoch,
    ) != (facts.header.run_id, owner[0], owner[1], intent.device_id, intent.dispatch_epoch):
        raise ValueError("Dispatch intent does not match its original Operation and binding.")
    if (
        decision.kind not in {"query_operation", "cancel_operation"}
        and operation.ref.status != "pending"
    ):
        raise ValueError("A settled Operation cannot acquire a new invocation intent.")
    kind = {
        "tool_call": "tool",
        "device_action": "device",
        "delegate": "delegation",
        "ask_human": "human_task",
    }.get(decision.kind)
    if kind is not None and operation.ref.kind != kind:
        raise ValueError("Dispatch Operation kind differs from its original Action.")


def _validate_task_dispatch(
    facts: RunFactSlice, changes: RunFactChanges, intent: DispatchIntent
) -> None:
    """Approval and effect verification retain their original request association."""
    if (
        intent.operation_id is None
        or intent.device_id is not None
        or intent.dispatch_epoch is not None
    ):
        raise ValueError(
            "Human dispatch needs its task identity and cannot claim a physical dispatch."
        )
    operation = next(
        (item for item in changes.operations if item.ref.operation_id == intent.operation_id),
        facts.operations[intent.operation_id],
    )
    expected_kind = "approval" if intent.purpose == "guardrail_approval" else "human_task"
    if (
        operation is None
        or operation.ref.kind != expected_kind
        or operation.ref.status != "pending"
    ):
        raise ValueError("Dispatch requires the pending original approval or human task.")
    header = changes.header or facts.header
    request = intent.effective_request
    if (request.get("operation_id"), request.get("run_id"), request.get("request_id")) != (
        intent.operation_id,
        header.run_id,
        operation.ref.target_id,
    ):
        raise ValueError("Human dispatch changed its original request or task identity.")
    payload = request.get("payload")
    if not isinstance(payload, Mapping):
        raise ValueError("Human dispatch requires its original structured request.")
    if intent.purpose == "guardrail_approval":
        association = next(
            (
                item
                for item in header.guardrail_review_escalations
                if item.operation_id == intent.operation_id
            ),
            None,
        )
        if association is None or request.get("kind") != operation.ref.kind:
            raise ValueError("Approval dispatch has no canonical Guardrail association.")
        iteration = request.get("correlation_id")
        index = association.decision_index
        proposal = facts.proposals.get(iteration) if isinstance(iteration, str) else None
        if (
            proposal is None
            or proposal.status != "accepted"
            or proposal.iteration_id != iteration
            or proposal.group_id != operation.ref.decision_group_id
            or type(payload.get("input_revision")) is not int
            or proposal.input_revision != payload["input_revision"]
            or index != operation.ref.decision_index
            or not 0 <= index < len(proposal.decisions)
            or proposal.action_ids[index] != payload.get("action_id")
            or payload.get("proposal_digest")
            != proposal_action_digest(
                header.run_id,
                proposal.iteration_id,
                proposal.input_revision,
                proposal.decisions[index].to_event_payload(),
            )
        ):
            raise ValueError("Approval dispatch differs from its accepted proposal.")
        reviewed_decision = payload.get("reviewed_decision")
        if not isinstance(reviewed_decision, Mapping):
            raise ValueError("Approval dispatch requires its original reviewed decision.")
        if (
            request.get("request_id") != association.request_id
            or payload.get("policy_id") != association.policy_id
            or payload.get("decision_group_id") != operation.ref.decision_group_id
            or payload.get("decision_index") != association.decision_index
            or stable_json_hash(reviewed_decision)
            != stable_json_hash(association.reviewed_decision.to_event_payload())
        ):
            raise ValueError("Approval dispatch differs from the original reviewed request.")
        return
    verification = next(
        (
            item
            for item in header.recovery_verifications
            if item.operation_id == intent.operation_id
        ),
        None,
    )
    if (
        verification is None
        or request.get("kind") != verification.kind
        or operation.ref.operation_name != verification.kind
        or intent.purpose != verification.kind
    ):
        raise ValueError("Verification dispatch has no canonical Recovery association.")
    target = verification.target
    if verification.generation != intent.control_generation:
        raise ValueError("Verification dispatch changed its original generation.")
    expected = {
        "generation": verification.generation,
        "target_run_id": target.run_id,
        "target_operation_id": target.operation_id,
        "device_id": target.device_id,
        "dispatch_epoch": target.dispatch_epoch,
    }
    if verification.kind == "effect_verification":
        expected.update(
            target_digest=verification.target_digest,
            fence_revision=verification.fence_revision,
            question=verification.question,
        )
        if tuple(payload.get("options", ())) != target.effect_options:
            raise ValueError("Effect verification changed its original answer choices.")
    if request.get("request_id") != verification.request_id or any(
        payload.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Verification dispatch changed its original physical target.")


def _action_identity(action_id: str) -> tuple[str, int]:
    group_id, marker, index = action_id.rpartition(":action:")
    if not marker or not group_id or not index.isdecimal():
        raise ValueError("Dispatch intent requires a canonical Action identity.")
    return group_id, int(index)
