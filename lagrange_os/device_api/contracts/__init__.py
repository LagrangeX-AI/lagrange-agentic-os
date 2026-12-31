"""Device API contract descriptors and request schemas."""

from lagrange_os.common.errors import DeviceOperationObservationError
from lagrange_os.device_api.contracts.capabilities import (
    CapabilityExecutionContext,
    CapabilityExecutionMode,
    CapabilityExecutionState,
    CapabilityOutcome,
    CapabilityRequest,
    CapabilityResult,
    CapabilityRiskLevel,
    CapabilitySafetyHook,
    CapabilitySpec,
)
from lagrange_os.device_api.contracts.cleanup import (
    DeviceCleanupContext,
    DeviceCleanupResult,
    DeviceCloseEvidence,
)
from lagrange_os.device_api.contracts.generic import (
    GenericCapabilityPhysical,
)
from lagrange_os.device_api.contracts.initialization import DeviceInitializationDeps
from lagrange_os.device_api.contracts.operation_context import (
    DeviceOperationContext,
    DeviceOperationReceipt,
)
from lagrange_os.device_api.contracts.topology import (
    DeviceInstanceSpec,
    DeviceTopology,
    TopologyConstraintValue,
)

__all__ = [
    "GenericCapabilityPhysical",
    "DeviceOperationContext",
    "DeviceOperationObservationError",
    "DeviceOperationReceipt",
    "DeviceCleanupResult",
    "DeviceCloseEvidence",
    "DeviceCleanupContext",
    "DeviceInitializationDeps",
    "CapabilityOutcome",
    "CapabilityExecutionMode",
    "CapabilityExecutionContext",
    "CapabilityExecutionState",
    "CapabilityRequest",
    "CapabilityResult",
    "CapabilityRiskLevel",
    "CapabilitySpec",
    "DeviceInstanceSpec",
    "DeviceTopology",
    "CapabilitySafetyHook",
    "TopologyConstraintValue",
]
