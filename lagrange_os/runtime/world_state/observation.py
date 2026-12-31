"""One revocable observation capability for device and OS producers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock

from lagrange_os.common.errors import StructuredError
from lagrange_os.runtime.contracts.scene import RuntimeScene
from lagrange_os.runtime.world_state.observation_delivery import RuntimeObservationDelivery
from lagrange_os.world_state.observation import (
    Observation,
    ObservationAuthority,
    ObservationBinding,
    ObservationContext,
    ObservationReceipt,
)


@dataclass(frozen=True)
class RuntimeObservationSink:
    """Freeze trusted identity and permissions, sharing Runtime delivery ownership.

    Local generation revokes old connections. Delivery keeps the producer's
    source_generation and source_generation_order. Closing the handle revokes
    future submissions while Runtime retains each accepted item.
    """

    delivery: RuntimeObservationDelivery
    scene: RuntimeScene
    runtime_instance_id: str
    bindings: tuple[ObservationBinding, ...]
    run_id: str | None = None
    action_id: str | None = None
    generation: int = 0
    is_write_allowed: Callable[[], bool] = lambda: True
    allow_runtime_status: bool = False
    _closed: bool = field(default=False, init=False, repr=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.action_id is not None and self.run_id is None:
            raise ValueError("Observation Action requires its original Run.")
        if not self.runtime_instance_id.strip() or self.generation < 0:
            raise ValueError("Observation authority requires valid Runtime identity/generation.")
        object.__setattr__(self, "bindings", tuple(self.bindings))
        keys = tuple((item.device_id, item.source) for item in self.bindings)
        if len(set(keys)) != len(keys):
            raise ValueError("Observation authority repeats a device/source binding.")

    def report(self, observation: Observation) -> ObservationReceipt:
        """Validate the fixed grant and accept an immutable item without external I/O."""
        if not isinstance(observation, Observation):
            raise TypeError("ObservationSink.report requires an Observation.")
        if not self._write_permitted():
            return _rejected(observation, "permission_revoked")
        binding = next(
            (
                item
                for item in self.bindings
                if item.device_id == observation.device_id and item.source == observation.source
            ),
            None,
        )
        if binding is None:
            return _rejected(observation, "source_or_group_denied")
        authority = self._authority(binding)
        rejected = authority.check(observation, allow_runtime_status=self.allow_runtime_status)
        if rejected is not None:
            return rejected
        # submit is local admission only; no provider I/O occurs under this lock.
        with self._lock:
            if self._closed:
                return _rejected(observation, "closed")
            return self.delivery.submit(observation, authority.context)

    def authorities(self) -> tuple[ObservationAuthority, ...]:
        """Snapshot fixed grants before sampling; closed or revoked capabilities deny access."""
        if not self._write_permitted():
            raise PermissionError("Observation capability has been revoked.")
        with self._lock:
            if self._closed:
                raise PermissionError("Observation capability is closed.")
            return tuple(self._authority(binding) for binding in self.bindings)

    def _write_permitted(self) -> bool:
        try:
            return self.is_write_allowed()
        except Exception:  # noqa: BLE001 - permission failure must deny admission.
            return False

    def _authority(self, binding: ObservationBinding) -> ObservationAuthority:
        context = ObservationContext(
            self.scene.scene_id,
            self.scene.scene_epoch,
            self.runtime_instance_id,
            binding.binding_id,
            self.run_id,
            self.action_id,
        )
        return ObservationAuthority(binding, context)

    def close(self) -> None:
        """Revoke new admission; Runtime still owns delivery of accepted items."""
        with self._lock:
            object.__setattr__(self, "_closed", True)


def _rejected(observation: Observation, reason: str) -> ObservationReceipt:
    return ObservationReceipt(
        observation.event_id,
        "rejected",
        StructuredError(
            f"world_state.observation.{reason}",
            f"Observation authority rejected this item: {reason}.",
            source="runtime",
        ),
    )
