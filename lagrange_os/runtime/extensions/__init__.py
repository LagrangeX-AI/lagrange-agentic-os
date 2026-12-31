"""Runtime extension registration, activation, and policy helpers."""

from lagrange_os.runtime.extensions.activator import (
    ExtensionActivationPlan,
    ExtensionActivator,
    ResolvedExtension,
)
from lagrange_os.runtime.extensions.device_integration import (
    AnomalyAwareDeviceProvider,
    AnomalyReporter,
)
from lagrange_os.runtime.extensions.policies import default_extension_composition_policy
from lagrange_os.runtime.extensions.registry import (
    InMemoryExtensionRegistry,
    RegisteredExtension,
)

__all__ = [
    "AnomalyAwareDeviceProvider",
    "AnomalyReporter",
    "ExtensionActivationPlan",
    "ExtensionActivator",
    "InMemoryExtensionRegistry",
    "RegisteredExtension",
    "ResolvedExtension",
    "default_extension_composition_policy",
]
