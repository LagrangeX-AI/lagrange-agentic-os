"""Local core preparation and selected physical device initialization evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lagrange_os.common.errors import StructuredError
from lagrange_os.runtime.storage.identity import StorageLocator


@dataclass(frozen=True)
class DevicePreparation:
    """Actual initialization state, including a caller timeout with a live original worker."""

    device_id: str
    state: Literal["initializing", "ready", "failed"]
    pending_initialization: bool
    error: StructuredError | None


@dataclass(frozen=True)
class RuntimePreparation:
    """Core readiness, external binding and physical initialization remain separate facts."""

    runtime_instance_id: str
    core_ready: bool
    bound: bool
    storage_locator: StorageLocator
    devices: tuple[DevicePreparation, ...]

    @property
    def ready(self) -> bool:
        """Scene readiness requires the same original binding and all selected devices ready."""
        return (
            self.core_ready
            and self.bound
            and all(
                item.state == "ready" and not item.pending_initialization for item in self.devices
            )
        )
