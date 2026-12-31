"""DeviceProfile aggregate execution profile."""

from __future__ import annotations

from typing import Mapping

from lagrange_os.device_api.contracts import (
    CapabilitySafetyHook,
    CapabilitySpec,
    DeviceTopology,
)
from lagrange_os.device_api.execution.device_executor import DeviceExecutor
from lagrange_os.world_state import CapabilityView, WorldDevice


class DeviceProfile:
    """Dependency-inverted capability profile for one device provider."""

    def __init__(
        self,
        topology: DeviceTopology,
        capabilities: tuple[CapabilitySpec, ...],
        physical_adapter_class: type[object],
        physical_adapter_config: Mapping[str, object] | None = None,
        safety_hooks: tuple[CapabilitySafetyHook, ...] = (),
    ) -> None:
        """Create a static profile without constructing a physical adapter.

        `topology` is the complete upward deployment view. The profile does not choose
        task order, assign multi-robot work, or perform fallback decisions.
        Runtime startup creates physical adapters; Run executors borrow them.
        Physical adapters implement the complete generic request interface.
        """
        if not isinstance(topology, DeviceTopology):
            raise TypeError("DeviceProfile.topology must be DeviceTopology.")
        if not all(isinstance(capability, CapabilitySpec) for capability in capabilities):
            raise TypeError("DeviceProfile.capabilities must contain CapabilitySpec values.")
        capability_names = tuple(capability.name for capability in capabilities)
        duplicate = next(
            (name for name in capability_names if capability_names.count(name) > 1),
            None,
        )
        if duplicate is not None:
            raise ValueError(f"Duplicate capability name: {duplicate}")
        if not isinstance(physical_adapter_class, type):
            raise TypeError("DeviceProfile.physical_adapter_class must be a class.")
        if not callable(getattr(physical_adapter_class, "initialize_device", None)):
            raise TypeError(
                "DeviceProfile.physical_adapter_class must implement initialize_device()."
            )
        if not all(
            callable(getattr(physical_adapter_class, name, None))
            for name in ("execute_capability", "get_operation", "cancel_operation")
        ):
            raise TypeError("Physical class must implement GenericCapabilityPhysical.")
        self.topology = topology
        self.device_type = topology.device_type
        self.capabilities = capabilities
        self.physical_adapter_class = physical_adapter_class
        self.physical_adapter_config = dict(physical_adapter_config or {})
        self.safety_hooks = safety_hooks

    def capability_specs(self) -> tuple[CapabilitySpec, ...]:
        """Return canonical capability specs exposed by this profile."""
        return self.capabilities

    def capability_names(self) -> tuple[str, ...]:
        """Return all capability names exposed by this device type."""
        return tuple(sorted(spec.name for spec in self.capabilities))

    def world_devices(self) -> tuple[WorldDevice, ...]:
        """Project complete static device definitions for world-state registration."""

        capabilities = tuple(
            CapabilityView(
                name=spec.name,
                description=spec.description,
                input_schema=spec.input_schema,
                output_schema=spec.output_schema,
                risk_level=spec.risk_level,
                requires_approval=spec.requires_approval,
                supported_profiles=spec.supported_profiles,
                max_timeout_s=spec.max_timeout_s,
            )
            for spec in self.capabilities
        )
        return tuple(
            WorldDevice(
                device_id=instance.device_id,
                device_type=self.device_type,
                capabilities=capabilities,
                properties=dict(instance.constraints),
                metadata={"resource_ids": instance.resource_ids},
            )
            for instance in self.topology.instances
        )

    def create_physical(self, device_id: str) -> object:
        """Construct a device connection; Runtime owns initialization and close."""
        if not any(instance.device_id == device_id for instance in self.topology.instances):
            raise KeyError(f"Unknown device: {device_id}")
        return self.physical_adapter_class(**self.physical_adapter_config)

    def create_executor(self, device_id: str, *, physical: object) -> DeviceExecutor:
        """Create a Run wrapper borrowing an already initialized physical object."""
        for instance in self.topology.instances:
            if instance.device_id == device_id:
                return DeviceExecutor(
                    spec=instance,
                    capabilities=self.capabilities,
                    physical=physical,
                    safety_hooks=self.safety_hooks,
                )
        raise KeyError(f"Unknown device executor: {device_id}")
