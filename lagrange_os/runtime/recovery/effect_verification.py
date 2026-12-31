"""Associate human observations of one sealed original action with current recovery control."""

from __future__ import annotations

from datetime import timedelta
from functools import partial
from math import isfinite
from typing import TYPE_CHECKING, Literal

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.time import format_iso, normalize_iso, now, now_iso
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    effect_status_eligible,
    operation_effect_verification_digest,
    requested_failure_response,
)
from lagrange_os.harness.operations.effect_verification import DeviceEffectVerification
from lagrange_os.harness.recovery.contracts import (
    DeviceEffectVerificationStatus,
    RecoveryHumanVerification,
)
from lagrange_os.harness.session.facts import (
    ApplyDeviceEffectVerification,
    RunChanges,
)
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control import ControlDecisionUnavailable
from lagrange_os.runtime.runs.state._recovery_reads import is_in_canonical_scope

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def request_device_effect_verification(
    runtime: AgentRuntime,
    root_run_id: str,
    target_run_id: str,
    target_operation_id: str,
    *,
    reason: str,
    timeout_s: float,
) -> RecoveryHumanVerification:
    """Persist one original request before submission; repeats retain its identity and deadline."""
    if not isinstance(reason, str) or not reason.strip() or len(reason.encode("utf-8")) > 4096:
        raise ValueError("Effect verification requires a nonempty reason within 4096 UTF-8 bytes.")
    if type(timeout_s) not in (int, float) or not 0 < timeout_s <= 86400 or not isfinite(timeout_s):
        raise ValueError("Effect verification timeout must be within (0, 86400] seconds.")
    return runtime._state_port._writer.call(
        root_run_id,
        partial(
            _request_original,
            runtime,
            root_run_id,
            target_run_id,
            target_operation_id,
            reason,
            timeout_s,
        ),
    )


def _request_original(
    runtime: AgentRuntime,
    root_id: str,
    target_run_id: str,
    operation_id: str,
    reason: str,
    timeout_s: float,
) -> RecoveryHumanVerification:
    from lagrange_os.runtime.operations.controls import submit_effect_verification

    root = runtime._control.find_snapshot(root_id)
    if root is None or root.root_run_id != root_id or root.closing or root.terminal is not None:
        raise _unavailable("An active original root is required.")
    if runtime._control.is_closing or root.ending_requested:
        raise _unavailable("Original root control is not ready for an effect request.")
    if runtime._components[root_id].human_task_provider is None:
        raise _unavailable("No human task provider is configured.")
    if not is_in_canonical_scope(runtime._state_port, target_run_id, root_id):
        raise _unavailable("The original action is outside this root tree.")
    header = runtime._state_port.read_facts(root_id).header
    for association in header.recovery_verifications:
        if (
            association.kind == "effect_verification"
            and association.target.run_id == target_run_id
            and association.target.operation_id == operation_id
        ):
            return association
    target = runtime._state_port.read_operation(target_run_id, operation_id)
    if target is None or not _eligible_target(target):
        raise _unavailable(
            "A confirmed original device terminal with an unknown effect is required."
        )
    assert target.ref.device_id is not None
    revision = runtime._control.incoming.original_fence_revision(
        target_run_id, operation_id, target.ref.dispatch_epoch
    )
    digest = operation_effect_verification_digest(target)
    key = stable_json_hash(
        {
            "root": root_id,
            "target": digest,
            "generation": root.generation,
            "fence_revision": revision,
        }
    )
    negative_option = ""
    if target.ref.effect_question is not None:
        negative_option = (
            f"{target.ref.effect_question}（not_completed 仅指目标未达成，不能证明无物理影响。）"
        )
    question = (
        f"{reason}\n核验原动作 {target.ref.operation_name} 的实际效果："
        f"Run {target_run_id}，Operation {operation_id}，设备 {target.ref.device_id}，"
        f"派发代次 {target.ref.dispatch_epoch}。原设备结果保持不变。"
        f"completed 表示原动作已完成；{negative_option}"
        "unconfirmed 结束本次核验，效果仍未知。核验不证明设备停稳。维修后的新状态不属于本次核验。"
    )
    association = RecoveryHumanVerification(
        request_id="effect_verification:" + key,
        operation_id="human:" + key,
        target=target.ref,
        generation=root.generation,
        deadline_at=format_iso(now() + timedelta(seconds=timeout_s)),
        kind="effect_verification",
        target_digest=digest,
        fence_revision=revision,
        question=question,
    )
    assert association.deadline_at is not None
    submit_effect_verification(
        runtime,
        root_id,
        association,
        generation=association.generation,
        deadline_at=association.deadline_at,
    )
    if association not in runtime._state_port.read_facts(root_id).header.recovery_verifications:
        raise _unavailable("Original effect verification admission changed before preparation.")
    return association


def _eligible_target(record: OperationRecord) -> bool:
    return (
        record.ref.kind == "device"
        and effect_status_eligible(record)
        and requested_failure_response(record) is None
        and record.outcome == "unknown"
        and record.source_evidence is not None
        and record.source_evidence.terminal_confirmed is True
        and record.verified_effect is None
        and record.app_effect_inference is None
    )


def effect_association_current(
    runtime: AgentRuntime, root_id: str, association: RecoveryHumanVerification
) -> bool:
    """Check current control and immutable original facts without creating execution authority."""
    root = runtime._control.find_snapshot(root_id)
    target = association.target
    if (
        association.kind != "effect_verification"
        or root is None
        or root.root_run_id != root_id
        or root.generation != association.generation
        or root.closing
        or root.ending_requested
        or root.terminal is not None
        or runtime._control.is_closing
        or target.device_id is None
    ):
        return False
    record = runtime._state_port.read_operation(target.run_id, target.operation_id)
    return bool(
        record is not None
        and record.ref == target
        and record.verified_effect is None
        and record.app_effect_inference is None
        and operation_effect_verification_digest(record) == association.target_digest
    )


def find_device_effect_verification(
    runtime: AgentRuntime,
    root_run_id: str,
    target_run_id: str,
    target_operation_id: str,
) -> RecoveryHumanVerification | None:
    """Read the unique persisted effect association for an exact original target.

    None means no match in this root's confirmed snapshot, not proof that a
    concurrent request was rejected. Unknown roots and read failures propagate;
    multiple matches raise RuntimeContractError instead of selecting an identity.
    This does not submit, reconcile, accept evidence or require live control.
    """
    facts = runtime._state_port.read_facts(root_run_id)
    matches = tuple(
        association
        for association in facts.header.recovery_verifications
        if association.kind == "effect_verification"
        and association.target.run_id == target_run_id
        and association.target.operation_id == target_operation_id
    )
    if len(matches) > 1:
        raise RuntimeContractError(
            "recovery.effect_verification.ambiguous",
            "Multiple effect verification associations address this original target.",
        )
    return matches[0] if matches else None


def read_device_effect_verification(
    runtime: AgentRuntime, root_id: str, request_id: str
) -> DeviceEffectVerificationStatus:
    """Read the canonical original task and separately accepted proof; never submit or accept."""
    facts = runtime._state_port.read_facts(root_id)
    association = next(
        (
            item
            for item in facts.header.recovery_verifications
            if item.request_id == request_id and item.kind == "effect_verification"
        ),
        None,
    )
    if association is None:
        raise KeyError(request_id)
    target = runtime._state_port.read_operation(
        association.target.run_id, association.target.operation_id
    )
    accepted = _accepted_status(root_id, association, target)
    if accepted is not None:
        return accepted
    task = runtime._state_port.read_operation(root_id, association.operation_id)
    outcome = _answer(association, task)
    if not effect_association_current(runtime, root_id, association):
        target = runtime._state_port.read_operation(
            association.target.run_id, association.target.operation_id
        )
        accepted = _accepted_status(root_id, association, target)
        if accepted is not None:
            return accepted
        return DeviceEffectVerificationStatus(association, "rejected", outcome)
    if task is not None and task.ref.status in {"failed", "cancelled"}:
        return DeviceEffectVerificationStatus(association, "expired", outcome)
    if (
        association.deadline_at is not None
        and now_iso() >= association.deadline_at
        and outcome is None
    ):
        return DeviceEffectVerificationStatus(association, "expired")
    if outcome == "unconfirmed":
        return DeviceEffectVerificationStatus(association, "unconfirmed", outcome)
    if task is not None and task.ref.status == "succeeded" and outcome is None:
        return DeviceEffectVerificationStatus(association, "rejected")
    return DeviceEffectVerificationStatus(association, "pending", outcome)


def _accepted_status(
    root_id: str, association: RecoveryHumanVerification, target: OperationRecord | None
) -> DeviceEffectVerificationStatus | None:
    if target is None or target.verified_effect is None:
        return None
    proof = target.verified_effect
    if (
        proof.request_id == association.request_id
        and proof.human_operation_id == association.operation_id
        and proof.root_run_id == root_id
        and proof.target_digest == association.target_digest
        and proof.generation == association.generation
        and proof.fence_revision == association.fence_revision
        and operation_effect_verification_digest(target) == proof.target_digest
    ):
        return DeviceEffectVerificationStatus(association, "accepted", proof.outcome, proof)
    return DeviceEffectVerificationStatus(association, "rejected", proof.outcome)


def _answer(
    association: RecoveryHumanVerification, task: OperationRecord | None
) -> Literal["completed", "not_completed", "unconfirmed"] | None:
    if (
        task is None
        or task.ref.kind != "human_task"
        or task.ref.status != "succeeded"
        or task.ref.operation_name != "effect_verification"
        or task.ref.operation_id != association.operation_id
        or task.ref.target_id != association.request_id
        or task.ref.idempotency_key != association.request_id
        or task.source_evidence is None
        or task.source_evidence.terminal_confirmed is not True
    ):
        return None
    selected = task.result.get("selected_option")
    responded = task.result.get("responded_at")
    if selected not in association.target.effect_options or not isinstance(responded, str):
        return None
    try:
        responded = normalize_iso(responded, "effect_verification.responded_at")
    except (TypeError, ValueError):
        return None
    if association.deadline_at is None or responded > association.deadline_at:
        return None
    if selected == "not_completed":
        return "not_completed"
    if selected == "completed":
        return "completed"
    return "unconfirmed"


def reconcile_effect_verification(
    runtime: AgentRuntime, root_id: str, association: RecoveryHumanVerification
) -> bool:
    """Accept a successful original answer under its original root generation."""
    from lagrange_os.runtime.operations.status_updates import publish_received_commit

    status = read_device_effect_verification(runtime, root_id, association.request_id)
    if status.disposition != "pending" or status.outcome is None or status.outcome == "unconfirmed":
        return False
    task = runtime._state_port.read_operation(root_id, association.operation_id)
    assert task is not None and task.source_evidence is not None
    responded_at = task.result["responded_at"]
    assert isinstance(responded_at, str) and association.target_digest is not None
    assert association.fence_revision is not None
    proof = DeviceEffectVerification(
        root_run_id=root_id,
        generation=association.generation,
        fence_revision=association.fence_revision,
        request_id=association.request_id,
        human_operation_id=association.operation_id,
        target_digest=association.target_digest,
        outcome=status.outcome,
        verified_at=responded_at,
        human_source=task.source_evidence,
    )
    target = association.target
    if not effect_association_current(runtime, root_id, association):
        return False
    try:
        mutation = runtime._state_port.apply(
            target.run_id,
            RunChanges((ApplyDeviceEffectVerification(target, proof),), now_iso()),
        )
    except ControlDecisionUnavailable:
        return False
    publish_received_commit(runtime, mutation)
    runtime._recovery.submit(root_id)
    return mutation.changed


def _unavailable(message: str) -> RuntimeContractError:
    return RuntimeContractError("recovery.effect_verification.unavailable", message)
