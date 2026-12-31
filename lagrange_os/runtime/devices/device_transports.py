"""Actual shared transport handles; Control owns construction and close users."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from threading import RLock, Thread, Timer, current_thread
from time import monotonic
from typing import cast

from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.device_api.contracts.cleanup import DeviceCleanupContext
from lagrange_os.device_api.contracts.initialization import DeviceTransportResource
from lagrange_os.runtime.control import ConstructionTicket, ResourceSnapshot, RuntimeControl
from lagrange_os.runtime.control.incoming import ControlBudget

_LOGGER = get_structured_logger(__name__)


@dataclass
class _CloseAttempt:
    """Only original worker/budget metadata; Control retains close authority."""

    progress: int = 1
    observed: int = 0
    worker: Thread | None = None
    detached: bool = False


class RuntimeDeviceTransports:
    """Transfer immutable handles into Control before provider startup.

    The thread table exists only to join actual workers. Close eligibility,
    first-close ownership and completion all remain in RuntimeControl.
    """

    def __init__(
        self,
        control: RuntimeControl,
        *,
        runtime_instance_id: str,
        on_settled: Callable[[], None] | None = None,
    ) -> None:
        self._control = control
        self._runtime_instance_id = runtime_instance_id
        self._on_settled = on_settled
        self._lock = RLock()
        self._attempts: dict[str, _CloseAttempt] = {}
        self._grace_deadline: float | None = None
        self._grace_timer: Timer | None = None

    def register(
        self,
        resource_id: str,
        resource: DeviceTransportResource,
        *,
        construction: ConstructionTicket | None,
        device_id: str,
    ) -> None:
        """Retain late resources and every actual factory sharing a transport."""
        if not resource_id.strip():
            raise ValueError("Transport resource_id must be non-empty.")
        self._control.devices.register_transport(
            device_id, f"device-transport:{resource_id}", resource, construction
        )

    def close(self, deadline: float) -> None:
        """Advance only on original progress, joining every actual cleanup worker."""
        self._join_workers(deadline)
        for item in self._control.devices.transport_snapshots():
            if not item.closed:
                self._start_close(item, cast(DeviceTransportResource, item.handle))
        self._join_workers(deadline)

    def _join_workers(self, deadline: float) -> None:
        with self._lock:
            attempts = tuple(attempt for attempt in self._attempts.values() if not attempt.detached)
        for attempt in attempts:
            worker = attempt.worker
            if worker is None or worker is current_thread() or worker.ident is None:
                continue
            # The external close segment may have returned while its final
            # notification is still blocked. Only actual Thread exit settles
            # that responsibility; the caller's wait remains bounded.
            worker.join(max(0.0, deadline - monotonic()))
            if worker.is_alive():
                continue
            with self._lock:
                if attempt.worker is worker:
                    attempt.worker = None

    def _start_close(self, item: ResourceSnapshot, handle: DeviceTransportResource) -> None:
        budget = self._control.read_budget(self._runtime_instance_id, "cleanup")
        if budget is None:
            raise RuntimeError("Transport cleanup requires its original Runtime cleanup budget")
        with self._lock:
            attempt = self._attempts.setdefault(item.resource_id, _CloseAttempt())
            if (
                attempt.detached
                or item.user_count
                or item.close_ticket is not None
                or attempt.worker is not None
                or attempt.progress <= attempt.observed
            ):
                return
            attempt.observed = attempt.progress
            worker = Thread(
                target=self._close_one,
                args=(item, attempt, handle, budget),
                name="device-transport-close",
                daemon=True,
            )
            attempt.worker = worker
            try:
                worker.start()
            except RuntimeError:
                attempt.worker = None
                attempt.observed -= 1
                raise

    def _close_one(
        self,
        item: ResourceSnapshot,
        attempt: _CloseAttempt,
        handle: DeviceTransportResource,
        budget: ControlBudget,
    ) -> None:
        key = item.resource_id
        ticket = self._control.resources.claim_resource_close(key, resume=bool(item.close_attempts))
        if ticket is None:
            with self._lock:
                attempt.observed = attempt.progress - 1
            return
        closed = False
        try:
            context = DeviceCleanupContext(
                budget.deadline_at,
                lambda retry: self._control.resources.admit_cleanup_step(
                    ticket, budget, retry=retry
                ),
                lambda: self._progress(key),
            )
            handle.close(context)
            closed = handle.closed is True
        except Exception as error:  # noqa: BLE001 - retain the original close failure.
            self._log_failure(key, error)
        finally:
            self._control.resources.finish_resource_close(ticket, closed=closed)
            with self._lock:
                detached = attempt.detached
            if not detached and self._on_settled is not None:
                self._on_settled()

    def abandon_expired(self, grace_s: float, wake: Callable[[], None]) -> None:
        """Hand eligible original transports to their native users after the binding grace."""
        pending = self.pending()
        with self._lock:
            eligible = tuple(key for key in pending if key in self._attempts)
            if not eligible:
                if self._grace_timer is not None:
                    self._grace_timer.cancel()
                    self._grace_timer = None
                return
            if self._grace_deadline is None:
                self._grace_deadline = monotonic() + grace_s
            remaining = self._grace_deadline - monotonic()
            if remaining > 0:
                if self._grace_timer is None:
                    self._grace_timer = Timer(remaining, wake)
                    self._grace_timer.daemon = True
                    self._grace_timer.start()
                return
        for key in eligible:
            self._detach(key)

    def _detach(self, key: str) -> None:
        item = next(
            (
                item
                for item in self._control.devices.transport_snapshots()
                if item.resource_id == key
            ),
            None,
        )
        if item is None or item.closed:
            return
        budget = self._control.read_budget(self._runtime_instance_id, "cleanup")
        if budget is None:
            raise RuntimeError("Transport handoff requires its original cleanup budget")
        handle = cast(DeviceTransportResource, item.handle)
        late = partial(self._start_late_close, key, handle, budget)
        if not self._control.abandoned.detach_resource(key, late, first_close_only=True):
            return
        with self._lock:
            attempt = self._attempts[key]
            if attempt.detached:
                return
            attempt.detached = True
        _LOGGER.warning(
            "Shared transport exceeded cleanup grace; its native owner retains the handle.",
            extra=structured_log_extra(
                runtime_instance_id=self._runtime_instance_id, resource_id=key
            ),
        )

    def _start_late_close(
        self, key: str, handle: DeviceTransportResource, budget: ControlBudget
    ) -> None:
        # Control has transferred this zero-user handle solely for local release.
        # It can neither admit new RPCs nor notify a retired Runtime about progress.
        def close() -> None:
            context = DeviceCleanupContext(budget.deadline_at, lambda _: False, lambda: None)
            try:
                handle.close(context)
            except Exception as error:  # noqa: BLE001 - report a detached provider failure.
                self._log_failure(key, error)

        Thread(target=close, name="device-transport-close", daemon=True).start()

    def _log_failure(self, key: str, error: Exception) -> None:
        _LOGGER.error(
            "Shared transport close failed.",
            extra=structured_log_extra(
                runtime_instance_id=self._runtime_instance_id,
                resource_id=key,
                error_type=type(error).__name__,
            ),
        )

    def _progress(self, key: str) -> None:
        with self._lock:
            if self._attempts[key].detached:
                return
            self._attempts[key].progress += 1
        if self._on_settled is not None:
            self._on_settled()

    def request_progress(self) -> None:
        """An explicit close input may observe originals again without renewing budget."""
        with self._lock:
            for attempt in self._attempts.values():
                attempt.progress += 1

    def pending(self) -> tuple[str, ...]:
        """Retain both Control resource calls and actual surrounding cleanup Threads."""
        pending = [
            item.resource_id
            for item in self._control.devices.transport_snapshots()
            if not item.closed
        ]
        with self._lock:
            pending.extend(
                key
                for key, attempt in self._attempts.items()
                if not attempt.detached and attempt.worker is not None and attempt.worker.is_alive()
            )
        return tuple(dict.fromkeys(pending))
