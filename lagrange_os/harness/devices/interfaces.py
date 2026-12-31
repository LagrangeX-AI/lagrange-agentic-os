"""Runtime device interfaces."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Mapping, Protocol, runtime_checkable

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import assert_json_safe
from lagrange_os.harness.devices.contracts import DeviceCapabilityGrant, RunDeviceView
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
)
from lagrange_os.harness.operations.results import InvocationResultPort
from lagrange_os.world_state import ObservationSink, ScopedWorldStateReader


@runtime_checkable
class RuntimeDeviceInterface(Protocol):
    """Runtime-only controlled device execution boundary returned by resolver.

    This is not an extension provider and does not expose DeviceExecutor,
    DeviceProfile, physical SDK objects, or vendor handles to Harness code.
    """

    def prepare_operation(
        self,
        operation: OperationRef,
        action_id: str,
        *,
        request: RuntimeCapabilityRequest,
        world_state: ScopedWorldStateReader,
        observations: ObservationSink,
    ) -> tuple[OperationRef, RuntimeDeviceInterface]:
        """Bind the original device epoch and return its immutable invocation handle.

        Raise DeviceGrantDenied before reservation if the capability is outside the grant.
        """
        ...

    def invoke_capability(
        self,
        request: RuntimeCapabilityRequest,
        *,
        world_state: ScopedWorldStateReader,
        observations: ObservationSink,
    ) -> RuntimeCapabilityResponse | Awaitable[RuntimeCapabilityResponse]:
        """Execute a governed request with its world reader and observation sink."""
        ...

    def get_operation(
        self,
        operation_id: str,
        *,
        world_state: ScopedWorldStateReader,
        observations: ObservationSink,
    ) -> OperationStatusUpdate:
        """Read original operation status without creating another execution."""
        ...

    def cancel_operation(
        self,
        operation_id: str,
        reason: str | None = None,
    ) -> OperationStatusUpdate: ...


@dataclass(frozen=True)
class RuntimeCapabilityRequest:
    """Harness-owned request for one controlled runtime device capability.

    The target device has already been selected by ``RuntimeDeviceResolver``.
    This request therefore carries capability inputs only, not another device
    selector or semantic workspace target.
    """

    run_id: str
    capability: str
    action_id: str | None = None
    operation: OperationRef | None = None
    params: Mapping[str, object] = field(default_factory=dict)
    constraints: Mapping[str, object] = field(default_factory=dict)
    timeout_s: float | None = None
    idempotency_key: str | None = None
    correlation_id: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)
    results: InvocationResultPort | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("RuntimeCapabilityRequest.run_id must be non-empty.")
        if not self.capability.strip():
            raise ValueError("RuntimeCapabilityRequest.capability must be non-empty.")
        if self.action_id is not None and not self.action_id.strip():
            raise ValueError("RuntimeCapabilityRequest.action_id must be non-empty.")
        if self.operation is not None and self.operation.run_id != self.run_id:
            raise ValueError("RuntimeCapabilityRequest.operation must belong to run_id.")
        if self.timeout_s is not None and self.timeout_s <= 0:
            raise ValueError("RuntimeCapabilityRequest.timeout_s must be greater than 0.")
        if self.idempotency_key is not None and not self.idempotency_key.strip():
            raise ValueError("RuntimeCapabilityRequest.idempotency_key must be non-empty.")
        if self.correlation_id is not None and not self.correlation_id.strip():
            raise ValueError("RuntimeCapabilityRequest.correlation_id must be non-empty.")
        assert_json_safe(self.params)
        assert_json_safe(self.constraints)
        assert_json_safe(self.metadata)


@dataclass(frozen=True)
class RuntimeCapabilityResponse:
    """Harness-owned response from one runtime device capability invocation."""

    success: bool
    data: Mapping[str, object] = field(default_factory=dict)
    operation_id: str | None = None
    operation_record: OperationRecord | None = None
    error: StructuredError | None = None

    def __post_init__(self) -> None:
        if self.success and self.error is not None:
            raise ValueError("RuntimeCapabilityResponse.success=True cannot include error.")
        if not self.success and self.error is None:
            raise ValueError("RuntimeCapabilityResponse.success=False requires error.")
        if self.operation_id is not None and not self.operation_id.strip():
            raise ValueError("RuntimeCapabilityResponse.operation_id must be non-empty.")
        if self.operation_record is not None:
            record_operation_id = self.operation_record.ref.operation_id
            if self.operation_id not in {None, record_operation_id}:
                raise ValueError("RuntimeCapabilityResponse operation identities must match.")
        assert_json_safe(self.data)


@dataclass(frozen=True)
class RuntimeDeviceResolveRequest:
    """Runtime-only request to resolve one controlled device interface."""

    run_id: str
    required_capabilities: tuple[str, ...] = ()
    device_id: str | None = None
    include_initializing: bool = False
    recovery_of: str | None = None

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("RuntimeDeviceResolveRequest.run_id must be non-empty.")
        if self.device_id is not None and not self.device_id.strip():
            raise ValueError("RuntimeDeviceResolveRequest.device_id must be non-empty.")
        if not all(
            isinstance(capability, str) and capability.strip()
            for capability in self.required_capabilities
        ):
            raise ValueError(
                "RuntimeDeviceResolveRequest.required_capabilities must contain strings."
            )


@dataclass(frozen=True)
class RuntimeDeviceResolveResult:
    """Result of resolving one controlled runtime device interface."""

    success: bool
    device: RuntimeDeviceInterface | None = None
    error: StructuredError | None = None
    matched_capabilities: tuple[str, ...] = ()
    selected_device_id: str | None = None

    def __post_init__(self) -> None:
        if self.success:
            if self.device is None:
                raise ValueError("RuntimeDeviceResolveResult.device must be present on success.")
            if self.error is not None:
                raise ValueError("RuntimeDeviceResolveResult.error must be empty on success.")
        else:
            if self.device is not None:
                raise ValueError("RuntimeDeviceResolveResult.device must be empty on failure.")
            if self.error is None:
                raise ValueError("RuntimeDeviceResolveResult.error must be present on failure.")
        if not all(
            isinstance(capability, str) and capability.strip()
            for capability in self.matched_capabilities
        ):
            raise ValueError(
                "RuntimeDeviceResolveResult.matched_capabilities must contain strings."
            )


@runtime_checkable
class RuntimeDeviceResolver(Protocol):
    """Resolve a runtime device selection request into a governed device handle.

    Kernel device execution resolves handles inside the Runtime after governance.
    Authorization remains with the original dispatch. Handles stay outside
    AgentContext, checkpoints and events.
    """

    def resolve(self, request: RuntimeDeviceResolveRequest) -> RuntimeDeviceResolveResult: ...


@runtime_checkable
class RuntimeDeviceBridge(RuntimeDeviceResolver, Protocol):
    """Bind existing device connections to governed root/child execution scopes."""

    def run_device_views(self) -> tuple[RunDeviceView, ...]:
        """Snapshot locally selected devices and this Run's narrowed permissions."""
        ...

    def device_available(self, device_id: str) -> bool:
        """Inspect current connectivity and local ownership without claiming a device."""
        ...

    def bind_device(self, device_id: str, *, run_id: str) -> StructuredError | None:
        """Acquire a selected Device's Run execution view, returning binding errors."""
        ...

    def usage_closed(self) -> bool:
        """Confirm that this scope no longer retains any owned device usage."""
        ...

    def close(self) -> Mapping[str, StructuredError | None]:
        """Close owned executors and return each device's terminal cleanup result."""
        ...

    def fence_device(self, device_id: str, *, run_id: str) -> int:
        """Block new physical dispatch and return the advanced Device epoch."""
        ...

    def clear_device_fence(self, device_id: str, *, expected_epoch: int) -> bool:
        """Clear only a matching idle Device fence."""
        ...

    def unsafe_device_ids(self) -> tuple[str, ...]:
        """Return fenced or still-active Devices in this root execution scope."""
        ...

    def owns_device_binding(self, device_id: str) -> bool:
        """Return whether this Run scope can prove the selected Device binding."""
        ...

    def prepare_operation_settlement(
        self, record: OperationRecord, *, state_revision: int
    ) -> Callable[[], None]:
        """Project committed facts/admission and return deferred external cleanup.

        Only the Runtime state owner supplies state_revision after arbitration.
        Versioned projections preserve local evidence without re-arbitrating it.
        Preparation is local-only and may run under root control. Invoke the
        returned callback once after releasing control locks. Preparation and
        cleanup errors propagate without rolling back accepted local facts.
        """
        ...

    def settle_operation(self, record: OperationRecord, *, state_revision: int) -> None:
        """Apply provider facts or a versioned canonical commit, then run cleanup."""
        ...

    def freeze_execution(self, generation: int) -> tuple[OperationRecord, ...]:
        """Atomically block root execution and snapshot accepted device facts."""
        ...

    def resume_execution(self, generation: int) -> bool:
        """Reopen root execution only for the matching recovery generation."""
        ...

    def execution_allowed(self) -> bool:
        """Return whether root device admission is open."""
        ...

    def read_device_operations(
        self, run_id: str, operation_ids: tuple[str, ...]
    ) -> tuple[OperationRecord, ...]:
        """Read isolated retained facts in requested order, omitting missing identities."""
        ...

    def device_operation_records(self) -> tuple[OperationRecord, ...]:
        """Return physical records retained independently of decision projection."""
        ...

    def scoped(
        self,
        device_grants: tuple[DeviceCapabilityGrant, ...],
        *,
        run_id: str,
    ) -> RuntimeDeviceBridge:
        """Return a non-owning child view whose grants cannot exceed this scope."""
        ...
