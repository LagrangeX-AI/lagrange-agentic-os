"""Resume original requests for business effect verification."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lagrange_os.harness.operations.contracts import operation_requires_settlement
from lagrange_os.runtime.recovery.scope import RecoveryEvidence

if TYPE_CHECKING:
    from lagrange_os.harness.recovery.contracts import RecoveryHumanVerification
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def reconcile_human_verifications(runtime: AgentRuntime, evidence: RecoveryEvidence) -> bool:
    """Consume effect answers and resume only their original pending requests."""
    from lagrange_os.runtime.operations.controls import submit_effect_verification
    from lagrange_os.runtime.recovery.effect_verification import (
        effect_association_current,
        reconcile_effect_verification,
    )

    root = next(item for item in evidence.facts if item.header.run_id == evidence.root_run_id)
    changed = False
    for association in root.header.recovery_verifications:
        if association.kind != "effect_verification":
            continue
        changed |= reconcile_effect_verification(runtime, evidence.root_run_id, association)
        task = root.operations.get(association.operation_id)
        if (
            (task is None or task.ref.status == "pending")
            and association.deadline_at is not None
            and effect_association_current(runtime, evidence.root_run_id, association)
        ):
            submit_effect_verification(
                runtime,
                evidence.root_run_id,
                association,
                generation=association.generation,
                deadline_at=association.deadline_at,
            )
    if runtime._components[evidence.root_run_id].human_task_provider:
        changed |= _request_declared_effects(runtime, evidence, root.header.recovery_verifications)
    return changed


def _request_declared_effects(
    runtime: AgentRuntime,
    evidence: RecoveryEvidence,
    associations: tuple[RecoveryHumanVerification, ...],
) -> bool:
    """Request a single answer for each eligible original action in the original tree."""
    from lagrange_os.runtime.contracts.errors import RuntimeContractError
    from lagrange_os.runtime.recovery.effect_verification import (
        _eligible_target,
        request_device_effect_verification,
    )

    changed = False
    asked = {
        (item.target.run_id, item.target.operation_id)
        for item in associations
        if item.kind == "effect_verification"
    }
    for original in evidence.records:
        ref = original.ref
        key = ref.run_id, ref.operation_id
        if (
            key in asked
            or not ref.effect_question
            or not operation_requires_settlement(original)
            or not _eligible_target(original)
            or not runtime._control.incoming.original_fence_revision(*key, ref.dispatch_epoch)
        ):
            continue
        try:
            request_device_effect_verification(
                runtime,
                evidence.root_run_id,
                *key,
                reason="请核对原动作的实际效果。",
                timeout_s=300,
            )
        except RuntimeContractError as error:
            if error.code != "recovery.effect_verification.unavailable":
                raise
        else:
            asked.add(key)
            changed = True
    return changed
