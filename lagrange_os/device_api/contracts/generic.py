"""Explicit generic physical capability interface; no local-method fallback."""

from typing import Protocol, runtime_checkable

from lagrange_os.device_api.contracts.capabilities import CapabilityRequest, CapabilityResult
from lagrange_os.device_api.contracts.cleanup import DeviceCleanupContext, DeviceCleanupResult
from lagrange_os.device_api.contracts.operation_context import DeviceOperationContext


@runtime_checkable
class GenericCapabilityPhysical(Protocol):
    """Execute complete governed requests using their Runtime-owned authority.

    Results are neutral lifecycle snapshots, including immediate terminal results
    with the original operation ID. They are not local sync/async method returns.
    Query/cancel preserve the original request; no implicit resubmit is allowed.
    Local request/receipt failures raise DeviceOperationObservationError without
    asserting provider status/effect/stop (breaking for direct callers).
    """

    def close(self, context: DeviceCleanupContext) -> DeviceCleanupResult:
        """Advance the original close within its fixed budget and retain unknown work.

        Repeated calls observe or advance that same close, never reissue its wire
        side effect. Real asynchronous completion calls ``context.notify_progress``.
        """
        ...

    def execute_capability(
        self,
        device_id: str,
        request: CapabilityRequest,
        *,
        operation_context: DeviceOperationContext,
    ) -> CapabilityResult:
        """Submit exactly this request; external uncertainty must preserve its identity."""
        ...

    def get_operation(
        self,
        device_id: str,
        request: CapabilityRequest,
        *,
        operation_context: DeviceOperationContext,
    ) -> CapabilityResult:
        """Query the original dispatch without creating or submitting another operation."""
        ...

    def cancel_operation(
        self,
        device_id: str,
        request: CapabilityRequest,
        *,
        operation_context: DeviceOperationContext,
        reason: str | None = None,
    ) -> CapabilityResult:
        """Request cancellation; acceptance alone does not prove physical stop."""
        ...
