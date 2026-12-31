"""Audited operator escape hatches for stuck root slots and device fences."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING

from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.time import now_iso
from lagrange_os.extensions.interfaces import ExtensionResourceOwner
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.contracts.run_control import (
    DeviceFenceForceClearReceipt,
    RootSlotForceReleaseReceipt,
)

if TYPE_CHECKING:
    from lagrange_os.runtime.control import InvocationReference, ProgressionTicket
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime

_LOGGER = get_structured_logger(__name__)


def _require_operator_reason(reason: str) -> str:
    if type(reason) is not str or not reason.strip():
        raise ValueError("Operator recovery reason must be a non-empty string.")
    return reason.strip()


def _detach_verification_workers(
    runtime: AgentRuntime, verifications: tuple[InvocationReference, ...]
) -> None:
    if not verifications:
        return
    from lagrange_os.runtime.operations.invocations import InvocationOwner

    for item in verifications:
        native = item.request.control_handle
        if isinstance(native, InvocationOwner) and native.operation is not None:
            with ExitStack() as release_workers:
                runtime._control.work.detach_call(
                    "verification", native.operation.target_id, release_workers
                )


def _abandon_member_resources(runtime: AgentRuntime, member_ids: tuple[str, ...]) -> None:
    from lagrange_os.runtime.runs.wake import cancel_budget_timers, cancel_timers, detach_timers

    registry = getattr(runtime, "_extension_resources", None)
    for member_id in member_ids:
        cancel_timers(runtime, member_id)
        cancel_budget_timers(runtime, member_id)
        detach_timers(runtime, member_id)
        if registry is None:
            continue
        owner = ExtensionResourceOwner("run", member_id)
        pending_ids = frozenset(
            item.extension_id for item in registry.reports(owner) if item.status != "closed"
        )
        if pending_ids:
            registry.abandon(owner, pending_ids)


def _detach_progressions(
    runtime: AgentRuntime, progressions: tuple[ProgressionTicket, ...], reason: str
) -> None:
    dispatcher = getattr(runtime, "_dispatcher", None)
    if dispatcher is None or not progressions:
        return
    release_error = RuntimeContractError(
        "runtime.run.force_released",
        f"Root slot was force-released by operator: {reason}",
    )
    for ticket in progressions:
        dispatcher.force_detach(ticket, error=release_error)


def _retire_detached_members(runtime: AgentRuntime, member_ids: tuple[str, ...]) -> None:
    port = getattr(runtime, "_state_port", None)
    diagnostics = getattr(runtime, "_diagnostics", None)
    for member_id in member_ids:
        if port is not None:
            port._writer.forget(member_id)
        if hasattr(runtime, "_components"):
            runtime._components.pop(member_id, None)
        runtime._control.abandoned.retire(member_id)
        if diagnostics is not None:
            diagnostics.finish(member_id)


def _audit_force_release(runtime: AgentRuntime, receipt: RootSlotForceReleaseReceipt) -> None:
    assert receipt.released_root_run_id is not None
    if (diagnostics := getattr(runtime, "_diagnostics", None)) is not None:
        diagnostics.emit(
            receipt.released_root_run_id,
            "operator_force_release_root_slot",
            {
                "released_root_run_id": receipt.released_root_run_id,
                "detached_run_ids": receipt.detached_run_ids,
                "released_device_ids": receipt.released_device_ids,
                "reason": receipt.reason,
                "released_at": receipt.released_at,
            },
        )
    _LOGGER.warning(
        "Operator force-released occupied root slot.",
        extra=structured_log_extra(
            runtime_instance_id=runtime.runtime_instance_id,
            root_run_id=receipt.released_root_run_id,
            detached_run_count=len(receipt.detached_run_ids),
            released_device_count=len(receipt.released_device_ids),
            reason=receipt.reason,
        ),
    )


def force_release_root_slot(
    runtime: AgentRuntime,
    *,
    reason: str,
    expected_root_run_id: str | None = None,
    expected_execution_generation: int | None = None,
) -> RootSlotForceReleaseReceipt:
    """Force-detach a stuck root tree and release root_slot after operator confirmation."""
    normalized = _require_operator_reason(reason)
    try:
        prepared = runtime._control.retirement.prepare_force_release_root_slot(
            reason=normalized,
            expected_root_run_id=expected_root_run_id,
            expected_execution_generation=expected_execution_generation,
        )
    except RuntimeError as error:
        raise RuntimeContractError("runtime.closed", str(error)) from error
    from lagrange_os.runtime.runs.spawn import revisit_spawns

    released_at = now_iso()
    revisit_spawns(runtime, prepared.root_run_id or expected_root_run_id)
    if prepared.root_run_id is None:
        return RootSlotForceReleaseReceipt(False, None, (), (), normalized, released_at)
    if not prepared.member_ids:
        from lagrange_os.runtime.runs.cancellation import request_local_cancellation

        request_local_cancellation(runtime, prepared.root_run_id, normalized)
    _detach_verification_workers(runtime, prepared.detached_verifications)
    _abandon_member_resources(runtime, prepared.member_ids)
    _detach_progressions(runtime, prepared.detached_progressions, normalized)
    detached = runtime._control.retirement.complete_force_release_root_slot(
        prepared.root_run_id, prepared.member_ids, reason=normalized
    )
    all_detached = tuple(dict.fromkeys((*prepared.member_ids, *detached)))
    receipt = RootSlotForceReleaseReceipt(
        True,
        prepared.root_run_id,
        all_detached,
        prepared.released_device_ids,
        normalized,
        released_at,
    )
    _audit_force_release(runtime, receipt)
    _retire_detached_members(runtime, all_detached)
    if hasattr(runtime, "_device_resources"):
        for device_id in prepared.released_device_ids:
            runtime._device_resources.publish_status(device_id)
    return receipt


def _audit_force_clear(
    runtime: AgentRuntime, receipt: DeviceFenceForceClearReceipt, *, scope_id: str
) -> None:
    if (diagnostics := getattr(runtime, "_diagnostics", None)) is not None:
        diagnostics.emit(
            scope_id,
            "operator_force_clear_device_fences",
            {
                "device_id": receipt.device_id,
                "cleared_fence_reasons": receipt.cleared_fence_reasons,
                "remaining_fence_reasons": receipt.remaining_fence_reasons,
                "fenced": receipt.fenced,
                "ready": receipt.ready,
                "fence_revision": receipt.fence_revision,
                "reason": receipt.reason,
                "cleared_at": receipt.cleared_at,
            },
        )
    _LOGGER.warning(
        "Operator force-cleared device fences.",
        extra=structured_log_extra(
            runtime_instance_id=runtime.runtime_instance_id,
            device_id=receipt.device_id,
            cleared_fence_reasons=receipt.cleared_fence_reasons,
            remaining_fence_reasons=receipt.remaining_fence_reasons,
            reason=receipt.reason,
        ),
    )


def force_clear_device_fences(
    runtime: AgentRuntime, device_id: str, *, reason: str
) -> DeviceFenceForceClearReceipt:
    """Force-clear stuck device fences after explicit operator confirmation."""
    if type(device_id) is not str or not device_id.strip():
        raise ValueError("Device identity must be a non-empty string.")
    normalized = _require_operator_reason(reason)
    if runtime._control.is_closing:
        raise RuntimeContractError(
            "runtime.closed", "Cannot force-clear device fences while Runtime is closing."
        )
    try:
        cleared, lease = runtime._control.devices.force_clear_fences(device_id, reason=normalized)
    except KeyError as error:
        raise RuntimeContractError(
            "runtime.device.not_found", f"Device not found: {device_id}"
        ) from error
    except RuntimeError as error:
        raise RuntimeContractError("runtime.closed", str(error)) from error
    if cleared and not lease.fenced and lease.run_id is not None:
        runtime._device_resources.notify_settled((lease.run_id,))
    receipt = DeviceFenceForceClearReceipt(
        device_id=device_id,
        cleared_fence_reasons=cleared,
        remaining_fence_reasons=lease.fence_reasons,
        fenced=lease.fenced,
        ready=lease.ready,
        fence_revision=lease.fence_revision,
        reason=normalized,
        cleared_at=now_iso(),
    )
    if cleared:
        runtime._device_resources.publish_status(device_id)
        _audit_force_clear(runtime, receipt, scope_id=lease.run_id or runtime.runtime_instance_id)
    return receipt
