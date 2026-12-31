"""Single Runtime-side projection of Scene devices for Agent-visible state.

The local catalogue built from validated ``DeviceProfile`` definitions is this
Runtime's fixed execution range, and the remote Scene is the authority on which
devices are assigned. Neither side alone can produce the view an Agent needs:
the local catalogue carries no live samples, and remote definitions are not the
contract that execution and governance actually enforce.

So exactly one merge happens here: static definitions always come from the
validated local catalogue, while Scene assignment, battery, position, sampling
time and freshness come from the remote response. Candidates are filtered
from this same merged projection.

The merge cannot live in the integration adapter: the world-state service is
created before any device exists, so an adapter can never hold the catalogue
without breaking that ordering.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from lagrange_os.common.errors import StructuredError
from lagrange_os.world_state import (
    WorldDevice,
    WorldMap,
    WorldState,
    WorldStateServiceError,
)


@dataclass(frozen=True)
class SceneDeviceProjection:
    """Project remote state onto the Runtime's fixed map and device catalogue."""

    catalogue: tuple[WorldDevice, ...]
    scene_id: str
    fixed_map: WorldMap | None
    scene_epoch: int

    def __post_init__(self) -> None:
        if self.fixed_map is not None and not isinstance(self.fixed_map, WorldMap):
            raise TypeError("SceneDeviceProjection.fixed_map must be a WorldMap or None.")

    def project(self, world_state: WorldState) -> WorldState:
        """Return the merged view, rejecting a response that is not this Scene.

        Device membership and type belong to the original allocation. Only the
        validated local profile supplies capabilities, even when the Scene
        captured an older discovery result.
        """

        self._require_scene(world_state)
        remote_by_id = {device.device_id: device for device in world_state.devices}
        self._require_members(remote_by_id)
        devices = tuple(
            _project_device(local, remote_by_id[local.device_id]) for local in self.catalogue
        )
        return replace(
            world_state,
            scene=replace(world_state.scene, world_map=self.fixed_map),
            devices=devices,
        )

    def _require_scene(self, world_state: WorldState) -> None:
        if (
            world_state.scene.scene_id != self.scene_id
            or world_state.scene_epoch != self.scene_epoch
        ):
            raise WorldStateServiceError(
                StructuredError(
                    code="world_state.scene.scope_mismatch",
                    message="World state belongs to another Scene than this Runtime.",
                    source="runtime",
                    details={
                        "expected_scene_id": self.scene_id,
                        "scene_id": world_state.scene.scene_id,
                    },
                )
            )

    def _require_members(self, remote_by_id: dict[str, WorldDevice]) -> None:
        """Match current capabilities, allowing older lists from a bound assignment."""

        local_by_id = {device.device_id: device for device in self.catalogue}
        if set(local_by_id) != set(remote_by_id):
            raise _catalogue_conflict(
                "Scene members do not match this Runtime's device catalogue.",
                details={
                    "missing_remotely": tuple(sorted(set(local_by_id) - set(remote_by_id))),
                    "unknown_locally": tuple(sorted(set(remote_by_id) - set(local_by_id))),
                },
            )
        for device_id, local in local_by_id.items():
            remote = remote_by_id[device_id]
            if local.device_type != remote.device_type:
                raise _catalogue_conflict(
                    "Scene device type does not match the local definition.",
                    details={"device_id": device_id, "device_type": remote.device_type},
                )
            local_names = tuple(capability.name for capability in local.capabilities)
            remote_names = tuple(capability.name for capability in remote.capabilities)
            if len(set(remote_names)) != len(remote_names):
                raise _catalogue_conflict(
                    "Scene device repeats a capability name.",
                    details={"device_id": device_id},
                )
            if remote.metadata.get("capabilities_at_assignment") is True and (
                "binding_id" in remote.metadata
            ):
                continue
            if set(local_names) != set(remote_names):
                raise _catalogue_conflict(
                    "Scene device capability names do not match the local definition.",
                    details={
                        "device_id": device_id,
                        "missing_remotely": tuple(sorted(set(local_names) - set(remote_names))),
                        "unknown_locally": tuple(sorted(set(remote_names) - set(local_names))),
                    },
                )


def _project_device(local: WorldDevice, remote: WorldDevice) -> WorldDevice:
    """Keep only this Scene's assignment alongside the local static metadata."""
    metadata = dict(local.metadata)
    metadata.pop("binding_id", None)
    if "binding_id" in remote.metadata:
        binding = remote.metadata["binding_id"]
        if not isinstance(binding, str) or not binding or binding != binding.strip():
            raise _catalogue_conflict(
                "Invalid Scene device assignment.",
                details={"device_id": local.device_id},
            )
        metadata["binding_id"] = binding
    return replace(local, metadata=metadata, device_states=remote.device_states)


def _catalogue_conflict(message: str, *, details: dict[str, object]) -> WorldStateServiceError:
    """Report a Runtime-level configuration/protocol fault, not a Run failure."""

    return WorldStateServiceError(
        StructuredError(
            code="world_state.scene.device_catalogue_conflict",
            message=message,
            source="runtime",
            details=details,
        )
    )
