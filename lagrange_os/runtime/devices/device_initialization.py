"""The device stage of Runtime creation: admit, construct, initialize, settle.

Split out of the resource pool so the pool is left owning what it is the
authority on - handles, connection generations, ownership and cleanup evidence -
while this module owns the bounded stage that fills it.

Two facts are deliberately kept apart here. ``provider_entered`` records that
this Runtime called into the provider and side effects may exist; ``physical``
records that a releasable handle was actually obtained. A constructor that opens
a connection and then raises leaves the first true and the second None, and the
close path must be able to tell that apart from a device that was never touched.
"""

from __future__ import annotations

from threading import Thread
from time import monotonic
from typing import TYPE_CHECKING, Any, cast

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.devices.device_stage import (
    initialization_failure,
    initialization_timeout,
)
from lagrange_os.runtime.threads import start_tracked_thread

if TYPE_CHECKING:
    from lagrange_os.runtime.devices.device_resources import RuntimeDeviceResources

_LOGGER = get_structured_logger(__name__)


def run_stage(pool: RuntimeDeviceResources) -> None:
    """Run the bounded device stage, leaving unfinished members pending.

    The orchestration is owned by the Runtime and keeps attempting members the
    stage budget did not reach. Expiry ends only this wait: in-flight threads
    and their late resources still belong to this Runtime.
    """

    with pool._lock:
        if pool._started or pool._closed:
            raise RuntimeContractError(
                "runtime.device.lifecycle", "Device resources already started or closed."
            )
        pool._started = True
    for device_id in pool.device_ids:
        pool.publish_status(device_id)
    if not pool._resources:
        pool._stage_done.set()
        return

    def register(thread: Thread) -> None:
        with pool._lock:
            pool._orchestrator = thread

    def abandon(exc: BaseException) -> None:
        # The stage never began, so every member stays queued rather than
        # pending against a thread that does not exist. Waiting on _stage_done
        # would otherwise never return.
        #
        # Its own code, not construction_failed: nothing was constructed and no
        # provider was entered, so a reader must not go looking for a device
        # that failed to build. The settlement already says as much -
        # provider_entered stays false, so close reports not_required.
        with pool._lock:
            pool._orchestrator = None
            for device_id, resource in pool._resources.items():
                _fail_locked(
                    pool, device_id, resource, "device.initialization.stage_unavailable", exc
                )
        for device_id in pool.device_ids:
            pool.publish_status(device_id)
        pool._stage_done.set()

    started = start_tracked_thread(
        target=lambda: _orchestrate(pool),
        name="runtime-device-init",
        register=register,
        on_start_failed=abandon,
    )
    if started:
        pool._stage_done.wait(pool._stage_timeout_s)


def _orchestrate(pool: RuntimeDeviceResources) -> None:
    """Attempt each device in turn, one at a time.

    Deliberately serial, unlike cleanup, which runs concurrently against a
    shared deadline. The Device API asks a provider for ``create_physical`` and
    ``initialize_device`` without declaring that either may be called
    concurrently, and the profile object those go through is shared by every
    device it defines. Overlapping them would impose a thread-safety
    requirement on third-party code that no contract states.

    The cost is real and belongs in the deployment's budget: a Scene of slow
    devices takes the sum of their initializations, not the slowest one. The
    per-device budget marks a slow attempt; the stage budget bounds create's
    wait. Neither authorizes concurrent entry into a still-running provider.
    """

    try:
        for device_id in pool.device_ids:
            if not accept_attempt(pool, device_id):
                continue
            if not _start_attempt(pool, device_id):
                continue
            with pool._lock:
                worker = pool._resources[device_id].thread
            if worker is None:
                continue
            _wait_for_attempt(pool, device_id, worker)
    finally:
        pool._stage_done.set()


def _wait_for_attempt(pool: RuntimeDeviceResources, device_id: str, worker: Thread) -> None:
    """Keep serial admission until provider exit, but yield promptly to close."""

    deadline = monotonic() + pool._device_timeout_s
    timed_out = False
    while worker.is_alive():
        with pool._lock:
            if pool._closed:
                # The orchestrator must cancel queued members, rather than wait
                # indefinitely behind a provider that close cannot interrupt.
                return
        remaining = deadline - monotonic()
        if remaining <= 0 and not timed_out:
            record_timeout(pool, device_id)
            timed_out = True
        # Joining in slices also observes close before the per-device timeout.
        # No provider or admission lock is held while waiting for actual exit.
        worker.join(0.05 if timed_out else min(0.05, max(0.0, remaining)))
    # The last in-worker status still sees a live initializer. Publish actual exit.
    pool.publish_status(device_id)


def _start_attempt(pool: RuntimeDeviceResources, device_id: str) -> bool:
    """Start one device's attempt, settling the device if the thread cannot run."""

    def register(thread: Thread) -> None:
        with pool._lock:
            pool._resources[device_id].initialization_call_exited.clear()
            pool._resources[device_id].thread = thread

    def failed(exc: BaseException) -> None:
        # Admission already accepted this device, so it must reach a terminal
        # state here: leaving the handle registered would make the pool report a
        # pending initialization forever.
        with pool._lock:
            resource = pool._resources[device_id]
            ticket = resource.construction
        if ticket is not None:
            if not any(item.ticket == ticket for item in pool.control.resources.constructions()):
                return
            try:
                pool.control.resources.finish_construction(ticket)
            except RuntimeError:
                return
        with pool._lock:
            _fail_locked(pool, device_id, resource, "device.initialization.failed", exc)
            resource.thread = None
        pool.publish_status(device_id)
        pool._on_initialization_settled(device_id)

    # Not a daemon: this thread may be mid-handshake with a physical device, and
    # having the interpreter kill it on exit would leave that device in a state
    # nobody observed. A provider that never returns therefore keeps the process
    # alive - close still returns, reporting the device as pending_initialization,
    # so the decision to abandon it belongs to the caller rather than to Runtime.
    return start_tracked_thread(
        target=lambda: attempt_device(pool, device_id),
        name=f"runtime-device-init:{device_id}",
        register=register,
        on_start_failed=failed,
    )


def accept_attempt(pool: RuntimeDeviceResources, device_id: str) -> bool:
    """Reserve initialization before provider entry through RuntimeControl."""
    try:
        ticket = pool.control.resources.reserve_construction(f"device-init:{device_id}")
    except (RuntimeError, BufferError):
        with pool._lock:
            resource = pool._resources[device_id]
            resource.phase = "cancelled"
            resource.error = StructuredError(
                code="device.initialization.cancelled",
                message="Device initialization admission is sealed.",
                source="runtime",
                details={"device_id": device_id},
            )
        pool.publish_status(device_id)
        return False
    with pool._lock:
        resource = pool._resources[device_id]
        resource.construction = ticket
        resource.phase = "constructing"
    return True


def attempt_device(pool: RuntimeDeviceResources, device_id: str) -> None:
    """Retain the actual initializer Thread through its final local notification."""
    with pool._lock:
        resource = pool._resources[device_id]
        ticket = resource.construction
    assert ticket is not None
    try:
        if not pool.control.resources.start_construction(ticket):
            with pool._lock:
                resource.phase = "cancelled"
            return
        _construct_and_initialize(pool, device_id)
    finally:
        pool.control.resources.finish_construction(ticket)
        try:
            pool.publish_status(device_id)
        finally:
            with pool._lock:
                resource.initialization_call_exited.set()
                resource.cleanup_progress += 1
            # No provider, storage or business callback after this exit marker.
            # The Runtime observer joins the retained Thread before retiring its resources.
            pool.notify_settled()


def _construct_and_initialize(pool: RuntimeDeviceResources, device_id: str) -> None:
    with pool._lock:
        resource = pool._resources[device_id]
        resource.provider_entered = True
        deps = pool._connection_deps(device_id, resource)
        profile = resource.profile
        ticket = resource.construction
    assert ticket is not None
    try:
        physical = profile.create_physical(device_id)
    except Exception as exc:  # noqa: BLE001 - provider construction boundary.
        record_failure(pool, device_id, "device.initialization.construction_failed", exc)
        return
    resource_id = f"device-physical:{device_id}"
    # Transfer occurs before initialize: Close sees the true factory user even
    # when initialize registers a client and then blocks indefinitely.
    pool.control.resources.register_construction_resource(ticket, resource_id, handle=physical)
    pool.control.devices.attach_device_resources(device_id, resource_ids=(resource_id,))
    with pool._lock:
        resource.physical = physical
        resource.resource_id = resource_id
        resource.phase = "initializing"
    if not pool.control.resources.claim_factory_publish(ticket):
        with pool._lock:
            resource.phase = "cancelled"
        return
    error_code = "device.initialization.failed"
    try:
        result = cast(Any, physical).initialize_device(device_id, deps)
        if result is not None:
            error_code = "device.initialization.invalid_result"
            raise TypeError("initialize_device must return None.")
        executor = profile.create_executor(device_id, physical=physical)
    except Exception as exc:  # noqa: BLE001 - provider initialization boundary.
        pool._set_connected(device_id, False, generation=_deps_generation(deps))
        record_failure(pool, device_id, error_code, exc)
        return
    publish = pool.control.resources.claim_factory_publish(ticket)
    with pool._lock:
        revision = resource.physical_revision.advance()
        resource.executor = executor
        resource.phase = "ready" if publish else "cancelled"
        connected = resource.connected
        resource.error = (
            None
            if connected
            else StructuredError(
                code="device.connection.unavailable",
                message="Device initialized while disconnected; execution is unavailable.",
                source="runtime",
                details={"device_id": device_id},
            )
        )
    if publish and connected:
        pool.control.devices.set_device_ready(device_id, True, physical_revision=revision)


def record_failure(pool: RuntimeDeviceResources, device_id: str, code: str, exc: Exception) -> None:
    """Settle one attributable initialization failure and hand back to cleanup."""

    with pool._lock:
        resource = pool._resources[device_id]
        _fail_locked(pool, device_id, resource, code, exc)
    # No traceback: structured logs can leave the node and provider text may
    # carry credentials or private configuration.
    _LOGGER.warning(
        "Device initialization failed.",
        extra=structured_log_extra(
            device_id=device_id, error_code=code, exception_type=type(exc).__name__
        ),
    )
    pool.publish_status(device_id)


def record_timeout(pool: RuntimeDeviceResources, device_id: str) -> None:
    """Mark an attempt whose thread outlived its budget; it keeps running."""

    with pool._lock:
        resource = pool._resources[device_id]
        if resource.phase in {"ready", "failed"}:
            return
        resource.error = initialization_timeout(device_id)
    pool.publish_status(device_id)


def _fail_locked(
    pool: RuntimeDeviceResources,
    device_id: str,
    resource: Any,
    code: str,
    exc: BaseException,
) -> None:
    """Record a terminal initialization failure; the pool lock is already held."""

    resource.phase = "failed"
    # The raw provider text may carry credentials, connection strings or private
    # configuration, so only a stable classification and the neutral context
    # leave this boundary. The original is logged locally.
    resource.error = initialization_failure(
        device_id, code, exc if isinstance(exc, Exception) else RuntimeError(str(exc))
    )


def _deps_generation(deps: object) -> int:
    from lagrange_os.runtime.devices.device_resources import deps_generation

    return deps_generation(cast(Any, deps))
