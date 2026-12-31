"""Retire each local device resource and report the provider's physical evidence.

Split out of the resource pool for the same reason the initialization stage was:
the pool is the authority on handles, ownership and evidence, while this module
owns the state machine that walks a device from "eligible" to "settled". The
pure decisions - what accrued evidence proves, what a failure classifies as -
live one level further out in ``device_cleanup_evidence``.

The provider owns one original close. Real local progress permits another
finite pass using its same deadline and attempt budget.
"""

from __future__ import annotations

from threading import Thread, current_thread
from time import monotonic
from typing import TYPE_CHECKING

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.device_api.contracts import DeviceCleanupContext, DeviceCleanupResult
from lagrange_os.runtime.contracts.close_report import DeviceCleanupReport
from lagrange_os.runtime.devices.device_cleanup_evidence import (
    classify_cleanup,
    issue_cleanup_stop,
    merge_cleanup_evidence,
)
from lagrange_os.runtime.threads import start_tracked_thread

if TYPE_CHECKING:
    from lagrange_os.runtime.devices.device_resources import (
        RuntimeDeviceResources,
        _DeviceResource,
    )

_LOGGER = get_structured_logger(__name__)


def advance(pool: RuntimeDeviceResources) -> None:
    """Start cleanup for devices that became eligible since the last pass.

    Idempotent and non-blocking: a device already settled or already being
    cleaned up is skipped, so repeated close calls never re-issue a physical
    stop and never wait on one.
    """

    with pool._lock:
        candidates = tuple(
            (device_id, resource)
            for device_id, resource in reversed(tuple(pool._resources.items()))
            if _startable_locked(pool, device_id, resource)
        )
        for _, resource in candidates:
            resource.cleanup_reserved = True
            resource.cleanup_call_exited.clear()
            resource.cleanup_observed = resource.cleanup_progress
    for device_id, resource in candidates:
        _start_worker(pool, device_id, resource)


def on_initialization_settled(pool: RuntimeDeviceResources) -> None:
    """Continue cleanup once an initialization that blocked it has ended.

    A device skipped by an earlier close because it was still initializing would
    otherwise keep a live connection that nothing ever closes: that pass is
    finished and a later close call only reports. So the initialization itself
    hands the device back to cleanup.
    """

    advance(pool)


def retained_device_ids(pool: RuntimeDeviceResources) -> tuple[str, ...]:
    """Return devices withheld from cleanup because their Run has not settled."""

    users = {item.resource_id for item in pool.control.resources.snapshot() if item.user_count}
    with pool._lock:
        return tuple(
            device_id
            for device_id, resource in pool._resources.items()
            if resource.resource_id in users
        )


def join(pool: RuntimeDeviceResources, deadline: float) -> None:
    """Wait for the running cleanup tasks up to one shared deadline.

    The tasks run concurrently, so this costs the slowest device rather than
    their sum, and a provider that never returns only spends the remaining
    budget instead of stranding the others.
    """

    current = current_thread()
    with pool._lock:
        initializers = tuple(
            resource.thread
            for resource in pool._resources.values()
            if resource.thread is not None
            and resource.thread is not current
            and resource.thread.ident is not None
        )
    for thread in initializers:
        thread.join(max(0.0, deadline - monotonic()))
    advance(pool)
    with pool._lock:
        # A cleanup task re-entering close must not wait for itself; that wait
        # could only be ended by the thread doing the waiting.
        threads = [
            resource.cleanup_thread
            for resource in pool._resources.values()
            if resource.cleanup_thread is not None
            and resource.cleanup_thread is not current
            and resource.cleanup_thread.ident is not None
        ]
    for thread in threads:
        # The provider exit marker may precede a blocked final notification.
        # Keep the actual Thread and return pending when this caller must leave.
        thread.join(max(0.0, deadline - monotonic()))
    # An original progress event can arrive just before its old worker exits.
    # Only this observed exit permits replacing that worker with the next pass.
    advance(pool)


def active_device_ids(pool: RuntimeDeviceResources) -> tuple[str, ...]:
    """Return devices whose cleanup task has not exited yet."""

    with pool._lock:
        return tuple(
            device_id
            for device_id, resource in pool._resources.items()
            if resource.cleanup_thread is not None and resource.cleanup_thread.is_alive()
        )


def reports(pool: RuntimeDeviceResources) -> tuple[DeviceCleanupReport, ...]:
    """Report the complete catalogue, including failed and pending members.

    ``error`` carries only the cleanup-stage error, while ``device_error``
    separately preserves any pre-cleanup initialization or connection failure.
    Neither field names an open duty, so ``settled`` ignores both.
    """

    with pool._lock:
        devices = []
        for device_id, resource in pool._resources.items():
            evidence = resource.cleanup_evidence or DeviceCleanupResult()
            devices.append(
                DeviceCleanupReport(
                    device_id=device_id,
                    stop_result=resource.stop_result or "unknown",
                    reporting_stopped=resource.reporting_stopped and not pool._status.is_running(),
                    callbacks_drained=resource.callbacks_drained
                    and not (
                        resource.cleanup_thread is not None and resource.cleanup_thread.is_alive()
                    ),
                    connection_closed=resource.connection_closed,
                    pending_initialization=pool._pending_initialization_locked(resource),
                    error=resource.cleanup_error,
                    binding_close=evidence.binding_close,
                    control_revoked=evidence.control_revoked,
                    physical_stop_confirmed=evidence.physical_stop_confirmed,
                    no_physical_effect=evidence.no_physical_effect,
                    device_error=resource.error,
                )
            )
        return tuple(devices)


def _start_worker(pool: RuntimeDeviceResources, device_id: str, resource: _DeviceResource) -> None:
    """Start outside the physical lock; only Control grants actual close."""

    def register(thread: Thread) -> None:
        with pool._lock:
            resource.cleanup_thread = thread

    def failed(exc: BaseException) -> None:
        with pool._lock:
            resource.cleanup_thread = None
            resource.cleanup_reserved = False
        _LOGGER.warning(
            "Device cleanup task could not be started.",
            extra=structured_log_extra(device_id=device_id, exception_type=type(exc).__name__),
        )

    start_tracked_thread(
        target=lambda: _close_one(pool, device_id, resource),
        name=f"runtime-device-close:{device_id}",
        register=register,
        on_start_failed=failed,
    )


def _startable_locked(
    pool: RuntimeDeviceResources, device_id: str, resource: _DeviceResource
) -> bool:
    """Report whether this device can be reserved for cleanup right now.

    Reserve through attempt completion: an unstarted thread is not alive,
    so liveness alone would permit duplicate cleanup workers. Actual close
    eligibility is checked independently by RuntimeControl in the worker.
    """

    if not resource.cleanup_requested or resource.cleanup_reserved:
        return False
    if resource.cleanup_thread is not None and resource.cleanup_thread.is_alive():
        return False
    if resource.cleanup_progress <= resource.cleanup_observed:
        return False
    if resource.cleanup_evidence is not None and resource.cleanup_evidence.fully_settled:
        return False
    if resource.phase == "constructing":
        return False
    if resource.phase == "initializing":
        # The factory still owns a user ticket. Only request_binding_close can
        # run until that user exits and returns its actual handle.
        return True
    return not (resource.thread is not None and resource.thread.is_alive())


def _close_one(pool: RuntimeDeviceResources, device_id: str, resource: _DeviceResource) -> None:
    try:
        _attempt_close(pool, device_id, resource)
    finally:
        with pool._lock:
            resource.cleanup_reserved = False
            resource.cleanup_call_exited.set()
        # After the exit marker, do not read providers/storage or call business
        # callbacks. This local notification never substitutes for Thread.join.
        pool.notify_settled()


def _attempt_close(pool: RuntimeDeviceResources, device_id: str, resource: _DeviceResource) -> None:
    """Settle one device, issuing its physical stop at most once.

    Only new actual progress permits another pass. A missing stop receipt
    cannot keep a retired local handle alive.
    """

    with pool._lock:
        physical = resource.physical
        entered = resource.provider_entered
        resource_id = resource.resource_id
        evidence = resource.cleanup_evidence or DeviceCleanupResult()
    if not entered:
        # The provider was never called, so nothing can exist to release.
        _settle_untouched(pool, resource)
        return
    if physical is None:
        # Entered the provider but obtained no handle: the constructor may
        # have opened a connection, started a thread or moved the device
        # before it raised. There is nothing to stop and nothing that proves
        # it ended, which is exactly what unknown means.
        _settle_without_handle(pool, device_id, resource)
        return
    assert resource_id is not None
    budget = pool.control.read_budget(pool._runtime_instance_id, "cleanup")
    if budget is None:
        raise RuntimeError("Physical cleanup requires the original Runtime cleanup budget.")
    snapshot = next(
        item for item in pool.control.resources.snapshot() if item.resource_id == resource_id
    )
    binding_only = bool(snapshot.user_count)
    if binding_only and not callable(getattr(physical, "request_binding_close", None)):
        return
    ticket = pool.control.resources.claim_resource_close(
        resource_id, resume=bool(snapshot.close_attempts), binding_only=binding_only
    )
    if ticket is None:
        return
    failures: list[str] = []
    merged = evidence
    context = DeviceCleanupContext(
        budget.deadline_at,
        lambda retry: pool.control.resources.admit_cleanup_step(ticket, budget, retry=retry),
        lambda: pool.notify_cleanup_progress(device_id),
        scope=pool.control.close_scope,
    )
    reporter_run_ids: tuple[str, ...] = ()
    try:
        reported = issue_cleanup_stop(physical, context, failures, binding_only=binding_only)
        if binding_only and reported.connection_closed:
            failures.append("native_users_still_active")
            reported = DeviceCleanupResult(binding_close=reported.binding_close)
        try:
            merged = merge_cleanup_evidence(evidence, reported)
        except ValueError:
            failures.append("binding_close_conflict")
        if merged.reporting_stopped and merged.callbacks_drained:
            reporter_run_ids = pool.control.calls.finish_resource_reports(ticket)
        _record_cleanup_outcome(pool, device_id, resource, merged, failures)
    finally:
        # This proves return of the actual resource call, not exit of the
        # surrounding worker. Pool reports retain that separate Thread duty.
        pool.control.resources.finish_resource_close(ticket, closed=merged.fully_settled)
        if reporter_run_ids:
            pool.notify_settled(reporter_run_ids)


def _settle_untouched(pool: RuntimeDeviceResources, resource: _DeviceResource) -> None:
    """Settle a device whose provider was never called.

    ``not_required`` is the one outcome that claims no resource exists, so
    it is only reachable from positive evidence: this Runtime never entered
    the provider for this device.
    """

    with pool._lock:
        if resource.phase == "queued":
            resource.phase = "cancelled"
        resource.stop_result = "not_required"
        resource.cleanup_evidence = DeviceCleanupResult(
            reporting_stopped=True,
            callbacks_drained=True,
            connection_closed=True,
            control_revoked=True,
            no_physical_effect=True,
        )
        resource.reporting_stopped = True
        resource.callbacks_drained = True
        resource.connection_closed = True
        resource.connected = False


def _settle_without_handle(
    pool: RuntimeDeviceResources, device_id: str, resource: _DeviceResource
) -> None:
    """Settle a device whose construction may have left side effects.

    No claim is made about reporting, callbacks or the connection: the
    Runtime holds no handle to check them with, and silence is not evidence.
    The deployment settles this device; Runtime never assumes it ended.
    """

    with pool._lock:
        resource.stop_result = "unknown"
        resource.connected = False
        resource.cleanup_error = StructuredError(
            code="device.close.construction_unsettled",
            message=(
                "Device construction failed after entering the provider; "
                "any resource it created cannot be verified as released."
            ),
            source="runtime_device_resources",
            details={"device_id": device_id},
        )


def _record_cleanup_outcome(
    pool: RuntimeDeviceResources,
    device_id: str,
    resource: _DeviceResource,
    evidence: DeviceCleanupResult,
    failures: list[str],
) -> None:
    """Store the accrued evidence and decide what it proves."""

    with pool._lock:
        resource.cleanup_evidence = evidence
        resource.connected = False
        resource.reporting_stopped = evidence.reporting_stopped
        resource.callbacks_drained = evidence.callbacks_drained
        resource.connection_closed = evidence.connection_closed
        resource.stop_result, resource.cleanup_error = classify_cleanup(
            device_id, evidence, unsafe=False, failures=failures
        )
