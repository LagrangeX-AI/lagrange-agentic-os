"""Public settlement result for one Runtime shutdown or failed creation.

This is a responsibility settlement, not a health snapshot: ``complete`` may
only be true when no task, action, core resource or device control duty remains
open. A device provider returning without raising is not evidence of cleanup, and a
lost connection is not evidence that a device stopped. Consumers map
``device_id`` to their own device identity; Runtime never reports whether an
external system released a device.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from lagrange_os.common.errors import StructuredError
from lagrange_os.device_api.contracts.cleanup import DeviceCloseEvidence
from lagrange_os.extensions.interfaces import ExtensionResourceOwner

DeviceStopResult = Literal["confirmed", "not_required", "failed", "unknown"]


@dataclass(frozen=True)
class DeviceCleanupReport:
    """Per-device cleanup evidence covering the complete local catalogue.

    ``not_required`` demands positive evidence that no resource was created and
    no action or in-flight initialization can still affect the device; it is
    never inferred from a disconnect. ``pending_initialization`` marks a
    construction or initialization attempt whose thread has not exited, which
    blocks completion regardless of whether a result was already delivered.

    ``error`` carries only the cleanup-stage failure or unconfirmed state.
    ``device_error`` separately preserves any pre-cleanup initialization or
    connection failure that kept the device from serving - a member that never
    initialized or stayed disconnected can settle cleanly without being
    indistinguishable from one that worked, and without mixing device state
    into cleanup errors. Neither field names an open duty, so ``settled``
    ignores both.

    ``reporting_stopped`` states that this device's producer has been sealed;
    it does not prove physical stop or delivery completion. Runtime separately
    reports accepted observations and the shared sender that still owns them.
    """

    device_id: str
    stop_result: DeviceStopResult
    reporting_stopped: bool
    callbacks_drained: bool
    connection_closed: bool
    pending_initialization: bool
    error: StructuredError | None = None
    binding_close: DeviceCloseEvidence | None = None
    control_revoked: bool = False
    no_physical_effect: bool = False
    physical_stop_confirmed: bool = False
    device_error: StructuredError | None = None

    @property
    def settled(self) -> bool:
        """Report local resource retirement independently of physical stop."""

        return (
            self.reporting_stopped
            and self.callbacks_drained
            and self.connection_closed
            and not self.pending_initialization
        )


@dataclass(frozen=True)
class ExtensionResourceReport:
    """Actual cleanup evidence for an explicitly Runtime-owned or Run-owned resource."""

    owner: ExtensionResourceOwner
    extension_id: str
    resource_id: str
    status: Literal["pending", "closed", "failed"]
    error: StructuredError | None = None
    latest_error: StructuredError | None = None


@dataclass(frozen=True)
class RuntimeCloseReport:
    """Runtime-owned settlement of one close or failed creation.

    ``devices`` covers the entire local catalogue, including failed, never
    initialized and pending members. The single documented exception is a
    first-phase creation failure that never reached the physical stage, where
    the catalogue does not exist yet and ``physical_initialization_started`` is
    false. ``delivery_errors`` holds the retained reasons for final rejection.
    Durable handoff and final rejection both retire the original observation.
    Only unresolved items in ``pending_observation_ids`` and an in-flight
    sender retain observation work. A rejection never implies durable handoff.

    Trace export is absent: the host owns the Provider and its bounded shutdown.
    Diagnostic failure never changes business settlement or cleanup completion.
    """

    runtime_instance_id: str | None
    complete: bool
    physical_initialization_started: bool
    pending_run_ids: tuple[str, ...] = ()
    pending_operation_ids: tuple[str, ...] = ()
    pending_core_resources: tuple[str, ...] = ()
    devices: tuple[DeviceCleanupReport, ...] = ()
    error: StructuredError | None = None
    delivery_errors: tuple[StructuredError, ...] = field(default_factory=tuple)
    extension_resources: tuple[ExtensionResourceReport, ...] = ()
    pending_observation_ids: tuple[str, ...] = ()
    pending_registration_ids: tuple[str, ...] = ()
    pending_execution_record_ids: tuple[str, ...] = ()

    @staticmethod
    def derive_complete(
        *,
        pending_run_ids: tuple[str, ...],
        pending_operation_ids: tuple[str, ...],
        pending_core_resources: tuple[str, ...],
        devices: tuple[DeviceCleanupReport, ...],
        extension_resources: tuple[ExtensionResourceReport, ...] = (),
        pending_observation_ids: tuple[str, ...] = (),
        pending_registration_ids: tuple[str, ...] = (),
        pending_execution_record_ids: tuple[str, ...] = (),
    ) -> bool:
        """Derive completion from settled evidence only, never from a bare flag."""

        return (
            not pending_run_ids
            and not pending_operation_ids
            and not pending_core_resources
            and not pending_observation_ids
            and not pending_registration_ids
            and not pending_execution_record_ids
            and all(device.settled for device in devices)
            and all(resource.status == "closed" for resource in extension_resources)
        )
