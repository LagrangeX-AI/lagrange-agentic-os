"""Provider-neutral models for the latest visible world state."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from lagrange_os.common.serialization import assert_json_safe, freeze_json_mapping, to_json_value
from lagrange_os.world_state.device_state import DeviceState
from lagrange_os.world_state.map import WorldMap


@dataclass(frozen=True)
class CapabilityView:
    """Provider-neutral capability metadata exposed by a device or entity."""

    name: str
    description: str
    input_schema: Mapping[str, object]
    output_schema: Mapping[str, object] = field(default_factory=dict)
    risk_level: str = "low"
    requires_approval: bool = False
    supported_profiles: tuple[str, ...] = ()
    max_timeout_s: float | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.name, "CapabilityView.name")
        _require_non_empty(self.description, "CapabilityView.description")
        _require_non_empty(self.risk_level, "CapabilityView.risk_level")
        object.__setattr__(self, "input_schema", freeze_json_mapping(self.input_schema))
        object.__setattr__(self, "output_schema", freeze_json_mapping(self.output_schema))
        if self.max_timeout_s is not None and self.max_timeout_s <= 0:
            raise ValueError("CapabilityView.max_timeout_s must be positive.")

    def to_mapping(self) -> dict[str, object]:
        """Return a JSON-safe representation for agent context payloads."""

        return {
            "name": self.name,
            "description": self.description,
            "input_schema": to_json_value(self.input_schema),
            "output_schema": to_json_value(self.output_schema),
            "risk_level": self.risk_level,
            "requires_approval": self.requires_approval,
            "supported_profiles": self.supported_profiles,
            "max_timeout_s": self.max_timeout_s,
        }


@dataclass(frozen=True)
class WorldDevice:
    """Device definition visible to agents and registered in world state."""

    device_id: str
    device_type: str
    capabilities: tuple[CapabilityView, ...]
    properties: Mapping[str, object]
    metadata: Mapping[str, object]
    device_states: Mapping[str, DeviceState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_device_states(self.device_states)
        _require_non_empty(self.device_id, "WorldDevice.device_id")
        _require_non_empty(self.device_type, "WorldDevice.device_type")
        _require_capabilities(self.capabilities, "WorldDevice.capabilities")
        object.__setattr__(self, "properties", freeze_json_mapping(self.properties))
        object.__setattr__(self, "metadata", freeze_json_mapping(self.metadata))
        object.__setattr__(self, "device_states", MappingProxyType(dict(self.device_states)))

    def to_mapping(self) -> dict[str, object]:
        """Return the complete JSON-safe device definition."""

        return {
            "device_id": self.device_id,
            "device_states": {key: value.to_mapping() for key, value in self.device_states.items()},
            "device_type": self.device_type,
            "capabilities": tuple(item.to_mapping() for item in self.capabilities),
            "properties": to_json_value(self.properties),
            "metadata": to_json_value(self.metadata),
        }


@dataclass(frozen=True)
class WorldScene:
    """Scene description with an optional validated static map.

    None explicitly means no map was supplied. Scene identity, Runtime epoch,
    map source version and map content digest are separate facts.
    """

    scene_id: str
    name: str
    description: str
    world_map: WorldMap | None
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        _require_non_empty(self.scene_id, "WorldScene.scene_id")
        _require_non_empty(self.name, "WorldScene.name")
        if not isinstance(self.description, str):
            raise ValueError("WorldScene.description must be a string.")
        if self.world_map is not None and not isinstance(self.world_map, WorldMap):
            raise TypeError("WorldScene.world_map must be a WorldMap or None.")
        assert_json_safe(self.metadata)

    def to_mapping(self) -> dict[str, object]:
        """Return the scene fields visible to an agent."""

        return {
            "scene_id": self.scene_id,
            "name": self.name,
            "description": self.description,
            "world_map": self.world_map.to_mapping() if self.world_map is not None else None,
            "metadata": to_json_value(self.metadata),
        }


@dataclass(frozen=True)
class WorldState:
    """Current Scene world view, independent of whether a Run exists.

    ``devices`` is the Scene's complete assigned membership, so an Agent can
    reason about devices it has not selected and about ones that are currently
    unusable. Selectable candidates are a filtered view of this same tuple;
    there is never a second device list carrying different definitions.
    """

    scene: WorldScene
    scene_epoch: int
    devices: tuple[WorldDevice, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.scene, WorldScene):
            raise TypeError("WorldState.scene must be a WorldScene.")
        if (
            isinstance(self.scene_epoch, bool)
            or not isinstance(self.scene_epoch, int)
            or self.scene_epoch <= 0
        ):
            raise ValueError("WorldState.scene_epoch must be a positive integer.")
        if not all(isinstance(device, WorldDevice) for device in self.devices):
            raise TypeError("WorldState.devices must contain WorldDevice values.")
        device_ids = tuple(device.device_id for device in self.devices)
        if len(set(device_ids)) != len(device_ids):
            raise ValueError("WorldState.devices must not repeat a device identity.")

    def to_mapping(self) -> dict[str, object]:
        """Return a JSON-safe projection for AgentContext."""

        return {
            "scene": self.scene.to_mapping(),
            "scene_epoch": self.scene_epoch,
            "devices": tuple(device.to_mapping() for device in self.devices),
        }


def _require_capabilities(capabilities: tuple[CapabilityView, ...], field_name: str) -> None:
    if not all(isinstance(item, CapabilityView) for item in capabilities):
        raise TypeError(f"{field_name} must contain CapabilityView values.")


def _require_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")


def _require_device_states(states: Mapping[str, DeviceState]) -> None:
    for key, value in states.items():
        _require_non_empty(key, "device_states key")
        if not isinstance(value, DeviceState):
            raise TypeError("device_states values must be DeviceState values.")
