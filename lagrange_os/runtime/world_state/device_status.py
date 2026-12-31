"""Generate OS-owned availability facts through the single Observation boundary."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Literal
from uuid import uuid4

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.time import now_iso
from lagrange_os.runtime.contracts.scene import RuntimeScene
from lagrange_os.runtime.control.incoming import IsolationRelease
from lagrange_os.runtime.world_state.observation import RuntimeObservationSink
from lagrange_os.runtime.world_state.observation_delivery import RuntimeObservationDelivery
from lagrange_os.world_state.observation import Observation, ObservationBinding, ObservationSource

DEVICE_RUNTIME_STATUS = "device_runtime_status"
InitializationState = Literal["pending", "ready", "failed"]
AvailabilityReason = Literal[
    "ready",
    "busy",
    "releasing",
    "fenced",
    "initializing",
    "disconnected",
    "failed",
    "closing",
    "not_ready",
]


@dataclass(frozen=True)
class DeviceRuntimeStatus:
    """Complete availability evidence from local device ownership, never a driver claim."""

    initialization_state: InitializationState
    connected: bool
    available: bool
    error: StructuredError | None = None
    availability_reason: AvailabilityReason | None = None
    isolation_id: str | None = None
    isolation_release: IsolationRelease | None = None

    def to_data(self) -> dict[str, object]:
        """Return the complete raw OS status group."""
        data: dict[str, object] = {
            "initialization_state": self.initialization_state,
            "connected": self.connected,
            "available": self.available,
            "error": None
            if self.error is None
            else {"code": self.error.code, "message": self.error.message},
        }
        if self.availability_reason is not None:
            data["availability_reason"] = self.availability_reason
        if self.isolation_id is not None:
            data["isolation_id"] = self.isolation_id
            if self.isolation_release is not None:
                data["isolation_release"] = {
                    "request_id": self.isolation_release.request_id,
                    "state": self.isolation_release.state,
                }
        return data


class DeviceRuntimeStatusReporter:
    """Generate original OS samples; Runtime's shared delivery owns all retries.

    Version orders fresh local snapshots; it is the OS source sequence, not a
    remote device sequence or local connection generation. Equal values at a new
    version are independent samples. Replayed versions and delivery retries never
    refresh a sample's original timestamp or identity.
    """

    def __init__(
        self,
        *,
        delivery: RuntimeObservationDelivery,
        scene: RuntimeScene,
        runtime_instance_id: str,
        bindings: tuple[ObservationBinding, ...],
        now: Callable[[], str] = now_iso,
    ) -> None:
        self._source = ObservationSource("os", runtime_instance_id)
        device_bindings = {item.device_id: item.binding_id for item in bindings}
        if any(device_bindings[item.device_id] != item.binding_id for item in bindings):
            raise ValueError("One Runtime device cannot have different observation bindings.")
        grants = tuple(
            ObservationBinding(
                binding_id, device_id, self._source, frozenset({DEVICE_RUNTIME_STATUS})
            )
            for device_id, binding_id in device_bindings.items()
        )
        self._sink = RuntimeObservationSink(
            delivery, scene, runtime_instance_id, grants, allow_runtime_status=True
        )
        self._delivery = delivery
        self._now = now
        self._lock = Lock()
        self._versions: dict[str, int] = {}
        self._errors: dict[str, StructuredError] = {}
        self._stopped = False

    def publish(self, device_id: str, status: DeviceRuntimeStatus, *, version: int) -> None:
        """Accept a newly sampled local status while preserving source ordering.

        This path is local-only and may be called under the pool's status lock.
        The caller must obtain a fresh snapshot before assigning a new version;
        rereading a cached status or retrying delivery must retain its version.
        Failed admission remains visible; a later status never invents a durable
        acknowledgement for the failed one.
        """
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError("Device status version must be a nonnegative integer.")
        sampled_at = self._now()
        with self._lock:
            if self._stopped:
                return
            if version <= self._versions.get(device_id, -1):
                return
            # Even a rejected newer fact fences older callbacks.
            self._versions[device_id] = version
            observation = Observation(
                event_id=f"os-status:{uuid4().hex}",
                device_id=device_id,
                state_group=DEVICE_RUNTIME_STATUS,
                source=self._source,
                source_generation=self._source.id,
                source_sequence=version,
                schema_version="device_runtime_status/v1",
                observed_at=sampled_at,
                sampled_at=sampled_at,
                payload=status.to_data(),
            )
            receipt = self._sink.report(observation)
            if receipt.status == "rejected":
                assert receipt.error is not None
                self._errors[device_id] = receipt.error
                return

    def stop(self, timeout_s: float) -> None:
        """Seal this producer; shared Runtime observation drain owns pending delivery."""
        with self._lock:
            self._stopped = True
            self._sink.close()

    def is_running(self) -> bool:
        """This producer owns no worker; delivery has its own tracked owner."""
        return False

    def undelivered(self) -> tuple[StructuredError, ...]:
        """Return admission errors; accepted items are reported by shared delivery."""
        with self._lock:
            return tuple(self._errors.values())
