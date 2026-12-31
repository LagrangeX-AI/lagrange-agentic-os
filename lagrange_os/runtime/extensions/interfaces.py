"""Typed construction dependencies for Runtime-owned extension providers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol

from lagrange_os.extensions.hooks import HookControl
from lagrange_os.extensions.interfaces import ExtensionResourceRegistrar
from lagrange_os.runtime.contracts.scene import RuntimeServiceContext


@dataclass(frozen=True)
class RuntimeExtensionDeps:
    """Frozen selected configuration, real Runtime identity and owned resources.

    This context exists before any Run. It carries no synthetic Run identity;
    borrowed App resources remain owned by the App and must not be registered.
    """

    config: Mapping[str, object]
    context: RuntimeServiceContext
    resources: ExtensionResourceRegistrar
    timeout_s: float
    hook_control: HookControl | None = None


class RuntimeExtensionProvider(Protocol):
    """Construct one selected Runtime-owned capability using its explicit context."""

    def create(self, deps: RuntimeExtensionDeps) -> object:
        """Return a provider-specific instance, transferring registered resources only."""
        ...
