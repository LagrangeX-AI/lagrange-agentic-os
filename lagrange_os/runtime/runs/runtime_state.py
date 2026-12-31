"""Canonical Runtime snapshots and original submissions shared by startup and delivery."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.serialization import from_json_dict, to_json_dict
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control import ResourceUseTicket
from lagrange_os.runtime.control.incoming import ControlBudget
from lagrange_os.runtime.external_calls import external_call
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime

_LOGGER = get_structured_logger(__name__)
_EXPIRED_RESOLVE_TIMEOUT_S = 1.0


@dataclass(frozen=True)
class RuntimeStorageSubmission:
    """The exact unconfirmed original and its real I/O/resource ownership."""

    request: storage.StorageCommit
    use: ResourceUseTicket
    registration_save: RuntimeReceiptSave | None = None


@dataclass
class RuntimeReceiptSave:
    """Keep one actual registration reply's save budget across physical submissions."""

    deadline: Deadline
    receipt: storage.StorageReceipt | None = None


def persist_runtime_snapshot(runtime: AgentRuntime) -> storage.OriginalRecord | None:
    """Adopt the fixed Profile and actual construction snapshot through the canonical provider."""
    if runtime._pending_runtime_commit is not None:
        raise RuntimeContractError(
            "runtime.storage.commit_unconfirmed",
            "An original Runtime storage commit remains unresolved.",
        )
    deadline = Deadline(runtime._scene_profile.call_timeout_s)
    snapshot = runtime.runtime_extension_snapshot()
    use = runtime._control.resources.acquire_resources((runtime._storage_resource_id,))
    try:
        with external_call("runtime.extension.provider_create_failed"):
            current = runtime._storage.read(
                storage.StorageScope(runtime.runtime_instance_id),
                storage.ReadRuntime(),
                timeout_s=deadline.remaining(),
            )
    finally:
        runtime._control.resources.release_resources(use)
    if (
        not isinstance(current, storage.StorageReadResult)
        or current.value is not None
        and not isinstance(current.value, storage.RuntimeFacts)
    ):
        raise RuntimeContractError(
            "runtime.storage.invalid_read", "Storage returned invalid Runtime facts."
        )
    restoring = runtime._storage_revision is None and current.revision is not None
    runtime._storage_revision = current.revision
    if isinstance(current.value, storage.RuntimeFacts) and current.value.snapshot is not None:
        if stable_json_hash(to_json_dict(current.value.profile)) != stable_json_hash(
            to_json_dict(runtime._scene_profile)
        ):
            raise RuntimeContractError(
                "runtime.storage.profile_conflict",
                "Storage namespace has another adopted Runtime Profile.",
            )
        if restoring:
            runtime._control.devices.released_isolations = current.value.released_isolations
            if current.value.recovery_budget is not None:
                runtime._control.restore_runtime_budget(
                    from_json_dict(current.value.recovery_budget, ControlBudget)
                )
            reference = storage.OriginalRef(f"{runtime.runtime_instance_id}:register", 1)
            use = runtime._control.resources.acquire_resources((runtime._storage_resource_id,))
            try:
                original = runtime._storage.read(
                    storage.StorageScope(runtime.runtime_instance_id),
                    storage.ReadOriginal(reference),
                    timeout_s=deadline.remaining(),
                ).value
            finally:
                runtime._control.resources.release_resources(use)
            if not isinstance(original, storage.OriginalRecord):
                raise RuntimeContractError(
                    "runtime.registration.original_missing", "Runtime registration is missing."
                )
            return original
        if stable_json_hash(to_json_dict(current.value.snapshot)) == stable_json_hash(
            to_json_dict(snapshot)
        ):
            return None
    next_version = 1 if runtime._storage_revision is None else runtime._storage_revision + 2
    request = storage.StorageCommit(
        f"{runtime.runtime_instance_id}:snapshot:{next_version}",
        storage.StorageScope(runtime.runtime_instance_id),
        (storage.ExpectedRevision(None, runtime._storage_revision),),
        runtime_facts=(
            replace(current.value, snapshot=snapshot)
            if isinstance(current.value, storage.RuntimeFacts)
            else storage.RuntimeFacts(runtime._scene_profile, snapshot)
        ),
        originals=(
            storage.OriginalRecord(
                storage.OriginalRef(snapshot.snapshot_id, next_version), snapshot
            ),
        ),
    )
    submit_runtime_commit(runtime, request, deadline=deadline)
    return None


@contextmanager
def _claim_runtime_io(runtime: AgentRuntime) -> Iterator[bool]:
    """Claim a single physical submission or lookup without nesting storage and Control locks."""
    with runtime._runtime_commit_io:
        claimed = not runtime._runtime_commit_active
        if claimed:
            runtime._runtime_commit_active = True
    try:
        yield claimed
    finally:
        if claimed:
            with runtime._runtime_commit_io:
                runtime._runtime_commit_active = False


def submit_runtime_commit(
    runtime: AgentRuntime,
    request: storage.StorageCommit,
    *,
    deadline: Deadline | None = None,
    registration_save: RuntimeReceiptSave | None = None,
) -> None:
    """Own actual I/O and retain the exact submission on every unconfirmed return."""
    deadline = deadline or Deadline(runtime._scene_profile.call_timeout_s)
    with _claim_runtime_io(runtime) as claimed:
        if not claimed:
            raise RuntimeContractError(
                "runtime.storage.commit_unconfirmed", "Runtime storage I/O remains active."
            )
        if runtime._pending_runtime_commit is not None:
            raise RuntimeContractError(
                "runtime.storage.commit_unconfirmed", "Runtime storage remains unresolved."
            )
        timeout_s = deadline.remaining()
        use = runtime._control.resources.acquire_resources((runtime._storage_resource_id,))
        candidate = RuntimeStorageSubmission(request, use, registration_save=registration_save)
        runtime._pending_runtime_commit = candidate
        try:
            with external_call("runtime.extension.provider_create_failed"):
                result = runtime._storage.commit(request, timeout_s=timeout_s)
        finally:
            runtime._control.resources.finish_resource_io(use)
        confirmed = _finish_runtime_commit(runtime, candidate, result)
    if not confirmed:
        raise RuntimeContractError(
            "runtime.storage.commit_unconfirmed",
            "Original Runtime storage commit has no confirmed outcome.",
        )
    if (
        registration_save is not None
        and result.status == "conflict"
        and result.reason == "revision_conflict"
    ):
        raise storage.StorageError("revision_conflict", "Runtime facts changed before reply save.")
    if result.status != "committed":
        raise RuntimeContractError(
            "runtime.storage.commit_rejected", "Runtime storage facts were not committed."
        )


def _finish_runtime_commit(
    runtime: AgentRuntime,
    candidate: RuntimeStorageSubmission,
    result: storage.StorageCommitResult,
) -> bool:
    if not isinstance(result, storage.StorageCommitResult) or result.status == "unknown":
        return False
    revision = None
    if result.status == "committed":
        receipt = result.receipt
        if (
            receipt is None
            or receipt.commit_id != candidate.request.commit_id
            or receipt.content_digest != storage.storage_commit_digest(candidate.request)
        ):
            raise RuntimeContractError(
                "runtime.storage.invalid_receipt",
                "Storage receipt does not identify the original Runtime submission.",
            )
        if not candidate.request.expected_revisions:
            expected = tuple(
                storage.HandoffProgress(
                    update.reference,
                    update.receiver_id,
                    update.expected_revision + 1,
                    update.status,
                    update.attempts,
                    deadline_at=update.deadline_at,
                    error=update.error,
                    attempt_limit=update.attempt_limit,
                    started_at=update.started_at,
                )
                for update in candidate.request.handoffs
            )
            if receipt.revisions or receipt.handoffs != expected:
                raise RuntimeContractError(
                    "runtime.storage.invalid_receipt",
                    "Storage receipt changed its original registration handoff.",
                )
        else:
            (expected_scope,) = candidate.request.expected_revisions
            before = expected_scope.revision
            revision = 0 if before is None else before + 1
            if receipt.revisions != (storage.ScopeRevision(None, revision),):
                raise RuntimeContractError(
                    "runtime.storage.invalid_receipt",
                    "Storage receipt changed its original Runtime revision vector.",
                )
        if revision is not None:
            runtime._storage_revision = revision
        if candidate.registration_save is not None:
            candidate.registration_save.receipt = receipt
    runtime._control.resources.release_resources(candidate.use)
    runtime._pending_runtime_commit = None
    return True


def _deadline_expired(deadline: Deadline) -> bool:
    try:
        deadline.remaining()
    except TimeoutError:
        return True
    return False


def _close_grace_expired(runtime: AgentRuntime) -> bool:
    control = getattr(runtime, "_control", None)
    return bool(
        control is not None
        and control.is_closing
        and control.abandoned.expired(runtime.runtime_instance_id)
    )


def _clear_expired_registration_save(
    runtime: AgentRuntime,
    save: RuntimeReceiptSave,
    *,
    commit_id: str | None,
    reason: str,
) -> None:
    if getattr(runtime, "_runtime_registration_save", None) is save:
        runtime._runtime_registration_save = None
        runtime._runtime_registration_response = None
    runtime._control.abandoned.degraded(
        runtime.runtime_instance_id,
        "runtime_registration_save",
        commit_id or "reply",
        reason,
    )
    _LOGGER.warning(
        "Expired runtime registration reply save cleared without blocking shutdown.",
        extra=structured_log_extra(
            runtime_instance_id=runtime.runtime_instance_id,
            commit_id=commit_id,
            reason=reason,
        ),
    )


def _retire_unconfirmed_runtime_commit(
    runtime: AgentRuntime,
    candidate: RuntimeStorageSubmission,
    *,
    reason: str,
) -> None:
    runtime._control.resources.release_resources(candidate.use)
    if runtime._pending_runtime_commit is candidate:
        runtime._pending_runtime_commit = None
    if candidate.registration_save is not None:
        _clear_expired_registration_save(
            runtime,
            candidate.registration_save,
            commit_id=candidate.request.commit_id,
            reason=reason,
        )
        return
    runtime._control.abandoned.degraded(
        runtime.runtime_instance_id,
        "runtime_storage_commit",
        candidate.request.commit_id,
        reason,
    )
    _LOGGER.warning(
        "Unconfirmed runtime storage commit retired after grace expiry.",
        extra=structured_log_extra(
            runtime_instance_id=runtime.runtime_instance_id,
            commit_id=candidate.request.commit_id,
            reason=reason,
        ),
    )


def _resolve_timeout_and_expiry(
    runtime: AgentRuntime, candidate: RuntimeStorageSubmission
) -> tuple[float, bool]:
    cap = runtime._scene_profile.call_timeout_s
    save = candidate.registration_save
    if save is None:
        if _close_grace_expired(runtime):
            return min(_EXPIRED_RESOLVE_TIMEOUT_S, cap), True
        return cap, False
    try:
        remaining = save.deadline.remaining()
    except TimeoutError:
        return min(_EXPIRED_RESOLVE_TIMEOUT_S, cap), True
    if _close_grace_expired(runtime):
        return min(_EXPIRED_RESOLVE_TIMEOUT_S, remaining), True
    return remaining, False


def _resolve_without_pending_commit(runtime: AgentRuntime) -> bool:
    save = getattr(runtime, "_runtime_registration_save", None)
    if save is None or save.receipt is not None:
        return True
    if _deadline_expired(save.deadline) or _close_grace_expired(runtime):
        _clear_expired_registration_save(
            runtime, save, commit_id=None, reason="save_deadline_expired"
        )
        return True
    return False


def _settle_resolved_runtime_commit(
    runtime: AgentRuntime,
    candidate: RuntimeStorageSubmission,
    result: storage.StorageCommitResult,
    *,
    expired: bool,
) -> bool:
    confirmed = _finish_runtime_commit(runtime, candidate, result)
    save = candidate.registration_save
    if confirmed:
        if save is None or save.receipt is not None:
            return True
        if expired:
            _clear_expired_registration_save(
                runtime,
                save,
                commit_id=candidate.request.commit_id,
                reason=f"expired_{result.status}",
            )
            return True
        return False
    if expired:
        _retire_unconfirmed_runtime_commit(runtime, candidate, reason="resolve_unconfirmed")
        return True
    return False


def resolve_runtime_commit(runtime: AgentRuntime, *, deadline: Deadline | None = None) -> bool:
    """Resolve only the original returned I/O; settle expired candidates boundedly."""
    with _claim_runtime_io(runtime) as claimed:
        if not claimed:
            return False
        candidate = runtime._pending_runtime_commit
        if candidate is None:
            return _resolve_without_pending_commit(runtime)
        timeout_s, expired = _resolve_timeout_and_expiry(runtime, candidate)
        # A caller's shorter I/O budget can postpone a read-back. It cannot
        # expire the original registration or discharge an unknown commit.
        if deadline is not None:
            timeout_s = min(timeout_s, deadline.remaining())
        try:
            with external_call("runtime.extension.provider_create_failed"):
                result = runtime._storage.resolve_commit(
                    candidate.request.scope,
                    candidate.request.commit_id,
                    timeout_s=timeout_s,
                )
        except Exception:
            if expired:
                _retire_unconfirmed_runtime_commit(runtime, candidate, reason="resolve_failed")
                return True
            raise
        return _settle_resolved_runtime_commit(runtime, candidate, result, expired=expired)
