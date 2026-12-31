"""Runtime containment and physical Scene projection for world-state reads."""

from dataclasses import dataclass, replace

from lagrange_os.common.errors import StructuredError
from lagrange_os.runtime.world_state.device_view import SceneDeviceProjection
from lagrange_os.world_state import (
    WorldState,
    WorldStateService,
    WorldStateServiceError,
)


@dataclass(frozen=True)
class RuntimeWorldStateReader:
    """Read physical facts for the Runtime Scene, independently of Run existence.

    Every read validates the fixed Scene and epoch, then passes
    through the single device projection so ordinary reads and recovery
    refreshes cannot disagree about what a device is. An explicit allowed-device
    projection is a read restriction; execution grants never supply that policy.
    """

    service: WorldStateService
    projection: SceneDeviceProjection
    allowed_device_ids: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if self.allowed_device_ids is not None:
            object.__setattr__(self, "allowed_device_ids", frozenset(self.allowed_device_ids))

    def get_world_state(self) -> WorldState:
        """Return the provider's latest state without exposing Run selection."""

        try:
            world_state = self.service.get_world_state()
        except WorldStateServiceError:
            raise
        except Exception as exc:
            raise _read_error("world_state.service.read_failed", exc) from None
        return self._validated(
            world_state, "World-state provider returned an invalid Scene snapshot."
        )

    def refresh_world_state(self, request_id: str) -> WorldState:
        """Re-read the Scene; refresh does not claim a new physical sample."""

        if not request_id.strip():
            raise ValueError("World-state refresh request_id must be non-empty.")
        try:
            world_state = self.service.refresh_world_state(request_id)
        except WorldStateServiceError:
            raise
        except Exception as exc:
            raise _read_error("world_state.service.refresh_failed", exc) from None
        return self._validated(
            world_state, "World-state refresh returned an invalid Scene snapshot."
        )

    def _validated(self, world_state: object, message: str) -> WorldState:
        if not isinstance(world_state, WorldState):
            raise WorldStateServiceError(
                StructuredError(
                    code="world_state.service.invalid_response",
                    message=message,
                    source="world_state",
                )
            )
        projected = self.projection.project(world_state)
        if self.allowed_device_ids is None:
            return projected
        return replace(
            projected,
            devices=tuple(
                device
                for device in projected.devices
                if device.device_id in self.allowed_device_ids
            ),
        )


def _read_error(code: str, exc: Exception) -> WorldStateServiceError:
    return WorldStateServiceError(
        StructuredError(
            code=code,
            message="World-state provider read failed.",
            source="world_state",
            details={"exception_type": type(exc).__name__},
        )
    )
