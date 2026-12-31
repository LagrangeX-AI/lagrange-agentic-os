"""Run-independent dependencies for initializing one physical connection."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from lagrange_os.device_api.contracts.cleanup import DeviceCleanupContext
from lagrange_os.world_state import ObservationSink


class IsolationSendFailed(ConnectionError):
    """The adapter could not send this decision. Leave the original hold in force."""


@runtime_checkable
class DeviceIsolationRelease(Protocol):
    """Submit one decision on the original binding. Only its hold closure confirms release."""

    def request_isolation_release(
        self, anomaly_id: str, isolation_id: str, request_id: str
    ) -> Future[bool] | None:
        """Return None for a completed send or raise IsolationSendFailed on failure.

        For an in-flight write the adapter owns the returned future and resolves
        it to True on write success or False on failure. The caller observes
        completion without waiting, cancelling or resending the decision.
        """
        ...


class DeviceTransportResource(Protocol):
    """One Runtime-owned shared transport, independent of physical bindings.

    close is idempotent and bounded. closed proves all owned workers and channels
    exited; returning from close alone does not supply that proof.
    """

    def close(self, context: DeviceCleanupContext) -> None:
        """Advance the original shutdown after all bindings retire, within its fixed budget."""
        ...

    @property
    def closed(self) -> bool:
        """Return whether the channel and all transport tasks actually ended."""
        ...


class ReconnectDisposition(Enum):
    """WAIT keeps the original disconnect pending. FINISHED retires this check."""

    WAIT = "wait"
    FINISHED = "finished"


@dataclass(frozen=True)
class ReconnectCheck:
    """Confirm the same disconnect while its original binding and session still apply.

    The predicate runs under the final control lock. It must only read local
    state, without waiting, acquiring adapter locks or invoking other services.
    """

    confirm: Callable[[Callable[[], bool]], bool]


@dataclass(frozen=True)
class DeviceInitializationDeps:
    """Runtime-owned telemetry and connection callbacks, never serialized.

    Providers bound their startup/close waits and stop old sampling sources before
    renewal. Each callback captures its original sink; a reconnect obtains a new
    sink rather than mutating the old callback identity. Connection notifications
    describe connectivity only, never physical stop confirmation.
    """

    observations: ObservationSink
    set_connected: Callable[[bool], None]
    renew_connection: Callable[[], DeviceInitializationDeps]

    runtime_instance_id: str | None = None
    register_transport: Callable[[str, DeviceTransportResource], None] | None = None
    # Only the OS decides whether this disconnect still needs review.
    begin_reconnect_check: Callable[[], ReconnectCheck | ReconnectDisposition] | None = None
