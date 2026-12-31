"""Device topology facts and eager profile loading."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Sequence, TypeAlias, cast

TopologyConstraintValue: TypeAlias = str | int | float | bool | tuple[str, ...]


@dataclass(frozen=True)
class DeviceInstanceSpec:
    """Deployment topology facts for one concrete device instance."""

    device_id: str
    resource_ids: tuple[str, ...] = ()
    constraints: dict[str, TopologyConstraintValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.device_id.strip():
            raise ValueError("DeviceInstanceSpec.device_id must be non-empty.")
        if not isinstance(self.resource_ids, tuple) or not all(
            isinstance(resource_id, str) and resource_id.strip()
            for resource_id in self.resource_ids
        ):
            raise ValueError("DeviceInstanceSpec.resource_ids must contain non-empty strings.")
        _validate_constraints(self.constraints)


@dataclass(frozen=True)
class DeviceTopology:
    """Eager value object for one device integration environment."""

    device_type: str
    instances: tuple[DeviceInstanceSpec, ...]

    def __post_init__(self) -> None:
        if not self.device_type.strip():
            raise ValueError("DeviceTopology.device_type must be non-empty.")
        if not self.instances:
            raise ValueError("DeviceTopology requires at least one device instance.")
        ids = tuple(instance.device_id for instance in self.instances)
        duplicate = next((item for item in ids if ids.count(item) > 1), None)
        if duplicate is not None:
            raise ValueError(f"duplicate device_id '{duplicate}'")

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        device_type: str | None = None,
    ) -> DeviceTopology:
        """Load and validate a topology JSON file immediately."""
        resolved = _resolve_topology_path(path)
        instances = _parse_instances(resolved)
        return cls(
            device_type=device_type or _device_type_from_path(resolved),
            instances=instances,
        )

    @classmethod
    def from_instances(
        cls,
        *,
        device_type: str,
        instances: Sequence[DeviceInstanceSpec],
    ) -> DeviceTopology:
        """Create a topology from already-normalized instance facts."""
        return cls(device_type=device_type, instances=tuple(instances))


def _parse_instances(path: Path) -> tuple[DeviceInstanceSpec, ...]:
    raw_profile = json.loads(path.read_text(encoding="utf-8"))
    raw_devices = raw_profile.get("devices", ())
    if not isinstance(raw_devices, list):
        raise ValueError(f"{path}: 'devices' must be a list")
    if not raw_devices:
        raise ValueError(f"{path}: 'devices' must not be empty")

    instances: list[DeviceInstanceSpec] = []
    seen: set[str] = set()
    for index, raw_device in enumerate(raw_devices):
        if not isinstance(raw_device, dict):
            raise ValueError(f"{path}: device #{index} must be an object")
        device_id = raw_device.get("device_id")
        if not isinstance(device_id, str):
            raise ValueError(f"{path}: device #{index} requires string device_id")
        if not device_id.strip():
            raise ValueError(f"{path}: device #{index} requires non-empty device_id")
        if device_id in seen:
            raise ValueError(f"{path}: duplicate device_id '{device_id}'")
        seen.add(device_id)
        instances.append(
            DeviceInstanceSpec(
                device_id=device_id,
                resource_ids=_resource_ids(raw_device.get("resource_ids", ())),
                constraints=_constraints(raw_device.get("constraints", {})),
            )
        )
    return tuple(instances)


def _device_type_from_path(path: Path) -> str:
    parent_parts = path.parent.parts
    try:
        devices_index = parent_parts.index("devices")
    except ValueError as exc:
        raise ValueError(f"{path}: topology path must live under a devices/ tree") from exc
    body_parts = parent_parts[devices_index + 1 :]
    if not body_parts:
        raise ValueError(f"{path}: topology path does not name a device type")
    return "_".join(body_parts)


def _resolve_topology_path(path: str | Path) -> Path:
    topology_path = Path(path)
    if topology_path.exists() or topology_path.is_absolute():
        return topology_path
    package_roots = {"integrations", "lagrange_os"}
    if not topology_path.parts or topology_path.parts[0] not in package_roots:
        return topology_path
    package_name = topology_path.parts[0]
    resource = resources.files(package_name).joinpath(*topology_path.parts[1:])
    if resource.is_file():
        return Path(str(resource))
    return topology_path


def _resource_ids(value: object) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise ValueError("topology field must be a list of strings")
    if not all(isinstance(item, str) for item in value):
        raise ValueError("topology field values must be strings")
    if not all(item.strip() for item in value):
        raise ValueError("topology field values must be non-empty strings")
    return tuple(value)


def _constraints(value: object) -> dict[str, TopologyConstraintValue]:
    if not isinstance(value, dict):
        raise ValueError("topology constraints must be an object")
    constraints: dict[str, TopologyConstraintValue] = {}
    for key, raw_value in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("topology constraint keys must be non-empty strings")
        if isinstance(raw_value, str | int | float | bool):
            constraints[key] = raw_value
            continue
        if isinstance(raw_value, list) and all(isinstance(item, str) for item in raw_value):
            constraints[key] = tuple(cast(list[str], raw_value))
            continue
        raise ValueError("topology constraint values must be scalar values or lists of strings")
    return constraints


def _validate_constraints(value: dict[str, TopologyConstraintValue]) -> None:
    for key, constraint in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("topology constraint keys must be non-empty strings")
        if isinstance(constraint, str | int | float | bool):
            continue
        if isinstance(constraint, tuple) and all(isinstance(item, str) for item in constraint):
            continue
        raise ValueError("topology constraint values must be scalar values or tuples of strings")


__all__ = ["DeviceInstanceSpec", "DeviceTopology", "TopologyConstraintValue"]
