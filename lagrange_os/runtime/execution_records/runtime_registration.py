"""Original Runtime registration and its canonical receiver acknowledgement."""

from __future__ import annotations

from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import TYPE_CHECKING
from uuid import uuid4

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.time import now_iso
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.contracts.execution import (
    ExecutionRecordsService,
    RuntimeRegistration,
    RuntimeRegistrationResult,
    validate_registration_receipt,
)
from lagrange_os.runtime.contracts.scene import RuntimeServiceContext
from lagrange_os.runtime.execution_records.registration_attempt import (
    claim_registration_attempt,
)
from lagrange_os.runtime.external_calls import ExternalCallFailed, external_call
from lagrange_os.runtime.runs.runtime_state import (
    RuntimeReceiptSave,
    resolve_runtime_commit,
    submit_runtime_commit,
)
from lagrange_os.runtime.storage import contracts as storage
from lagrange_os.runtime.storage.budgets import (
    delivery_remaining,
    original_with_budget,
    registration_update,
)
from lagrange_os.runtime.storage.identity import StorageLocator, StorageNamespace

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def resume_runtime_registration(runtime: AgentRuntime) -> RuntimeRegistrationResult:
    """Wait a bounded interval on the original registration worker; never duplicate a live call."""
    if runtime._runtime_registration_result.status in {"confirmed", "rejected"}:
        return runtime._runtime_registration_result
    completion = runtime._work.submit("start", runtime.runtime_instance_id)
    try:
        completion.result(timeout=min(runtime._scene_profile.call_timeout_s, 1.0))
    except FutureTimeoutError:
        pass
    return runtime._runtime_registration_result


def advance_runtime_registration(runtime: AgentRuntime) -> None:
    """Retain a returned reply before storage I/O; only retry the original unresolved RPC."""
    resolved = resolve_runtime_commit(runtime)
    save = getattr(runtime, "_runtime_registration_save", None)
    if save is not None and save.receipt is not None:
        _resume_after_saved_reply(runtime)
        return
    if runtime._control.is_closing:
        return
    deadline = (
        save.deadline if save is not None else Deadline(runtime._scene_profile.call_timeout_s)
    )
    if save is not None:
        try:
            deadline.remaining()
        except TimeoutError:
            return
    if not resolved and (runtime._pending_runtime_commit is not None or save is None):
        runtime._execution_report_delivery.retry_runtime_registration()
        return
    registration = runtime._runtime_registration
    scope = storage.StorageScope(runtime.runtime_instance_id)
    reference = storage.OriginalRef(f"{registration.request_id}:reply", 1)
    use = runtime._control.resources.acquire_resources((runtime._storage_resource_id,))
    try:
        previous = runtime._storage.read(
            scope, storage.ReadOriginal(reference), timeout_s=deadline.remaining()
        ).value
    finally:
        runtime._control.resources.release_resources(use)
    if isinstance(previous, storage.OriginalRecord):
        receipt = validate_registration_receipt(registration, previous.payload)
        assert isinstance(receipt, RuntimeRegistrationResult)
        if receipt.status == "pending":
            raise RuntimeContractError(
                "runtime.registration.invalid_reply", "Canonical Runtime reply must be final."
            )
        runtime._runtime_registration_result = receipt
        runtime._runtime_registration_response = None
        runtime._runtime_registration_save = None
        return
    response = runtime._runtime_registration_response
    receiver = next(
        item.registered.manifest.id
        for item in runtime._resolved_extensions
        if item.registered.manifest.type == "execution_records"
    )
    if response is None:
        progress = claim_registration_attempt(runtime, receiver, deadline=deadline)
        if progress is None:
            runtime._runtime_registration_result = RuntimeRegistrationResult(
                registration.request_id,
                runtime.runtime_instance_id,
                "pending",
                error=StructuredError(
                    "runtime.registration.budget_exhausted",
                    "The original registration remains unresolved after its fixed budget.",
                    source="runtime",
                ),
            )
            return
        ids = runtime._extension_resources.resource_ids(runtime._runtime_resource_owner, receiver)
        use = runtime._control.resources.acquire_resources(ids)
        try:
            response = register_runtime(
                runtime._execution_records,
                registration,
                timeout_s=delivery_remaining(progress, timeout_s=deadline.remaining()),
            )
        finally:
            runtime._runtime_registration_claim = None
            runtime._control.resources.release_resources(use)
        if response.status == "pending":
            runtime._runtime_registration_result = response
            runtime._execution_report_delivery.retry_runtime_registration()
            return
        runtime._runtime_registration_response = response
        save = RuntimeReceiptSave(Deadline(runtime._scene_profile.call_timeout_s))
        runtime._runtime_registration_save = save
    assert save is not None
    deadline = save.deadline
    use = runtime._control.resources.acquire_resources((runtime._storage_resource_id,))
    try:
        current = runtime._storage.read(
            scope, storage.ReadRuntime(), timeout_s=deadline.remaining()
        )
        stored_progress = runtime._storage.read(
            scope,
            storage.ReadHandoff(
                storage.OriginalRef(registration.request_id, 1),
                receiver,
            ),
            timeout_s=deadline.remaining(),
        ).value
    finally:
        runtime._control.resources.release_resources(use)
    if current.revision is None or not isinstance(stored_progress, storage.HandoffProgress):
        raise RuntimeContractError(
            "runtime.registration.original_missing",
            "Registration has no canonical original and receiver responsibility.",
        )
    submit_runtime_commit(
        runtime,
        storage.StorageCommit(
            f"{registration.request_id}:reply:{uuid4().hex}",
            scope,
            (storage.ExpectedRevision(None, current.revision),),
            originals=(storage.OriginalRecord(reference, response),),
            handoffs=(registration_update(stored_progress, response),),
        ),
        deadline=deadline,
        registration_save=save,
    )
    _resume_after_saved_reply(runtime)


def publish_saved_runtime_reply(runtime: AgentRuntime) -> bool:
    """Hand off a validated canonical reply in memory, including during Close; perform no I/O."""
    save = getattr(runtime, "_runtime_registration_save", None)
    if save is None or save.receipt is None:
        return False
    response = runtime._runtime_registration_response
    assert response is not None
    runtime._runtime_registration_result = response
    runtime._runtime_registration_response = None
    runtime._runtime_registration_save = None
    return True


def _resume_after_saved_reply(runtime: AgentRuntime) -> None:
    """Ordinary registration may wake observation delivery after the canonical handoff."""
    published = publish_saved_runtime_reply(runtime)
    if not published:
        return  # Close may already have handed off this same confirmed reply.
    if (
        hasattr(runtime, "_observation_delivery")
        and not runtime._control.is_closing
        and runtime._runtime_registration_result.status == "confirmed"
    ):
        runtime._observation_delivery.retry_pending()


def initialize_runtime_registration(
    runtime: AgentRuntime,
    context: RuntimeServiceContext,
    receiver_id: str,
    original: storage.OriginalRecord | None,
) -> None:
    """Retain the original registration once, then advance its existing delivery owner."""

    selected = next(
        item for item in runtime._resolved_extensions if item.registered.manifest.type == "storage"
    )
    manifest = selected.registered.manifest
    locator = StorageLocator(
        manifest.id,
        manifest.version,
        stable_json_hash(selected.config),
        StorageNamespace(
            context.runtime_instance_id,
            runtime.scene_scope.scene_id,
            runtime.scene_scope.scene_epoch,
        ),
    )
    if original is not None:
        saved = original.payload
        if (
            not isinstance(saved, RuntimeRegistration)
            or saved.context != context
            or saved.storage_locator != locator
            or original.receivers != (receiver_id,)
        ):
            raise RuntimeContractError(
                "runtime.registration.conflict", "Original Runtime registration differs."
            )
        registration = saved
    else:
        registration = RuntimeRegistration(
            f"{context.runtime_instance_id}:register",
            context,
            0,
            now_iso(),
            storage_locator=locator,
        )
    runtime._runtime_registration = registration
    runtime._runtime_registration_result = RuntimeRegistrationResult(
        registration.request_id, context.runtime_instance_id, "pending"
    )
    runtime._runtime_registration_response = None
    runtime._runtime_registration_save = None
    runtime._runtime_registration_claim = None
    if original is None:
        reference = storage.OriginalRef(registration.request_id, 1)
        submit_runtime_commit(
            runtime,
            storage.StorageCommit(
                f"{registration.request_id}:original",
                storage.StorageScope(context.runtime_instance_id),
                (storage.ExpectedRevision(None, runtime._storage_revision),),
                originals=(
                    original_with_budget(
                        storage.OriginalRecord(reference, registration, (receiver_id,)),
                        started_at=registration.created_at,
                        timeout_s=runtime._scene_profile.recovery_timeout_s,
                        attempt_limit=runtime._scene_profile.max_control_calls,
                    ),
                ),
            ),
        )
    advance_runtime_registration(runtime)
    if runtime._runtime_registration_result.status == "rejected":
        raise RuntimeContractError(
            "runtime.registration.rejected", "Original Runtime registration was rejected."
        )


def register_runtime(
    service: ExecutionRecordsService, registration: RuntimeRegistration, *, timeout_s: float
) -> RuntimeRegistrationResult:
    """Submit one original registration and validate its echoed Runtime identity."""
    context = registration.context
    try:
        with external_call("runtime.extension.provider_create_failed"):
            result = service.register_runtime(registration, timeout_s=timeout_s)
    except ExternalCallFailed:
        return RuntimeRegistrationResult(
            registration.request_id,
            context.runtime_instance_id,
            "pending",
            error=StructuredError(
                "runtime.registration.unknown",
                "Runtime registration confirmation is unavailable.",
                source="runtime",
            ),
        )
    validate_registration_receipt(registration, result)
    return result
