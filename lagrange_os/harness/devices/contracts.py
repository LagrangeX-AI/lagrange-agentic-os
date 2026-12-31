"""Runtime-facing device context projection contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from lagrange_os.common.errors import RuntimeContractError, StructuredError
from lagrange_os.world_state.state import CapabilityView


@dataclass(frozen=True)
class DeviceFailureResponse:
    """App choice of a provider signal and the sole capability eligible for human review."""

    signal: str
    capability: str

    def __post_init__(self) -> None:
        for value in (self.signal, self.capability):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("A device failure response needs a signal and capability.")


class DeviceGrantDenied(RuntimeContractError):
    """The requested capability was refused before reserving or dispatching the operation."""

    def __init__(self, error: StructuredError) -> None:
        super().__init__(error.code, error.message)
        self.error = error


@dataclass(frozen=True)
class DeviceCapabilityGrant:
    """Fixed child-run permission for capabilities on one initialized device."""

    device_id: str
    capabilities: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.device_id.strip():
            raise ValueError("DeviceCapabilityGrant.device_id must be non-empty.")
        if not self.capabilities or not all(
            isinstance(item, str) and item.strip() for item in self.capabilities
        ):
            raise ValueError("DeviceCapabilityGrant.capabilities must contain non-empty strings.")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("DeviceCapabilityGrant.capabilities must be unique.")

    def to_mapping(self) -> dict[str, object]:
        return {"device_id": self.device_id, "capabilities": self.capabilities}


@dataclass(frozen=True)
class RunDeviceView:
    """Read-only local execution permission, separate from physical world facts."""

    device_id: str
    device_type: str
    capabilities: tuple[CapabilityView, ...]
    runtime_status: str
    connected: bool
    fenced: bool
    authorized_profile: str | None = None

    def __post_init__(self) -> None:
        if not self.device_id.strip() or not self.device_type.strip():
            raise ValueError("RunDeviceView requires device identity and type.")
        if self.runtime_status not in {"initializing", "ready", "failed", "inactive"}:
            raise ValueError("RunDeviceView.runtime_status is invalid.")
        if not all(isinstance(item, CapabilityView) for item in self.capabilities):
            raise TypeError("RunDeviceView.capabilities must contain CapabilityView values.")

    def to_mapping(self) -> dict[str, object]:
        """Expose local device permissions and availability to the agent context."""
        return {
            "device_id": self.device_id,
            "device_type": self.device_type,
            "capabilities": tuple(item.to_mapping() for item in self.capabilities),
            "runtime_status": self.runtime_status,
            "connected": self.connected,
            "fenced": self.fenced,
            "authorized_profile": self.authorized_profile,
        }


@dataclass(frozen=True)
class DeviceSelection:
    """Confirmed identity of a governed selection request; conveys no permissions."""

    run_id: str
    device_id: str
    request_id: str

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, str) and value.strip()
            for value in (self.run_id, self.device_id, self.request_id)
        ):
            raise ValueError("DeviceSelection identities must be non-empty.")


@dataclass(frozen=True)
class EntitySelectionResult:
    """Exactly one confirmed selection identity or a registration failure."""

    selection: DeviceSelection | None = None
    error: StructuredError | None = None

    def __post_init__(self) -> None:
        if (self.selection is None) == (self.error is None):
            raise ValueError("EntitySelectionResult requires exactly one success or failure.")
        if self.selection is not None and not isinstance(self.selection, DeviceSelection):
            raise TypeError("EntitySelectionResult.selection must be DeviceSelection.")


class EntitySelector(Protocol):
    """Request governed selection without access to world or report mutation."""

    def select_entity(
        self, *, run_id: str, device_id: str, request_id: str, timeout_s: float
    ) -> EntitySelectionResult:
        """Return confirmation for the original controlled selection request."""
        ...
