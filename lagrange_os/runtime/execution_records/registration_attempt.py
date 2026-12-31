"""Fixed registration attempts retained with their original receiver responsibility."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.time import now, parse_iso
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.runs.runtime_state import submit_runtime_commit
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def claim_registration_attempt(
    runtime: AgentRuntime, receiver: str, *, deadline: Deadline | None = None
) -> storage.HandoffProgress | None:
    """Confirm one fixed attempt before RPC; an unknown claim cannot spend a second slot."""
    deadline = deadline or Deadline(runtime._scene_profile.call_timeout_s)
    registration = runtime._runtime_registration
    scope = storage.StorageScope(runtime.runtime_instance_id)
    reference = storage.OriginalRef(registration.request_id, 1)
    progress = read_registration_progress(runtime, receiver, deadline=deadline)
    claim = runtime._runtime_registration_claim
    if claim is None:
        limit = progress.attempt_limit
        original_deadline = progress.deadline_at
        if progress.attempts >= limit or now() >= parse_iso(
            original_deadline, "registration.deadline"
        ):
            return None
        claim = storage.HandoffUpdate(
            reference,
            receiver,
            progress.revision,
            "unknown",
            progress.attempts + 1,
            deadline_at=original_deadline,
            started_at=progress.started_at,
            attempt_limit=limit,
        )
        runtime._runtime_registration_claim = claim
    if progress.revision == claim.expected_revision:
        submit_runtime_commit(
            runtime,
            storage.StorageCommit(
                f"{registration.request_id}:attempt:{uuid4().hex}",
                scope,
                (),
                handoffs=(claim,),
            ),
            deadline=deadline,
        )
        progress = read_registration_progress(runtime, receiver, deadline=deadline)
    if (progress.revision, progress.attempts, progress.deadline_at, progress.attempt_limit) != (
        claim.expected_revision + 1,
        claim.attempts,
        claim.deadline_at,
        claim.attempt_limit,
    ):
        raise RuntimeContractError(
            "runtime.registration.claim_conflict",
            "Original registration attempt has different canonical progress.",
        )
    if now() >= parse_iso(progress.deadline_at, "registration.deadline"):
        return None
    return progress


def read_registration_progress(
    runtime: AgentRuntime, receiver: str, *, deadline: Deadline | None = None
) -> storage.HandoffProgress:
    """Read the one original registration's independent handoff version."""
    deadline = deadline or Deadline(runtime._scene_profile.call_timeout_s)
    use = runtime._control.resources.acquire_resources((runtime._storage_resource_id,))
    try:
        value = runtime._storage.read(
            storage.StorageScope(runtime.runtime_instance_id),
            storage.ReadHandoff(
                storage.OriginalRef(runtime._runtime_registration.request_id, 1),
                receiver,
            ),
            timeout_s=deadline.remaining(),
        ).value
    finally:
        runtime._control.resources.release_resources(use)
    if not isinstance(value, storage.HandoffProgress):
        raise RuntimeContractError(
            "runtime.registration.original_missing",
            "Registration has no original receiver responsibility.",
        )
    return value
