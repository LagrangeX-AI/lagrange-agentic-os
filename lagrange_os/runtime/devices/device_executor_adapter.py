"""Immutable original device handles; execution admission belongs to RuntimeControl."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import deep_copy_contract_value
from lagrange_os.device_api.contracts import (
    CapabilityExecutionContext,
    CapabilityRequest,
    DeviceOperationContext,
    DeviceOperationObservationError,
)
from lagrange_os.device_api.execution import CapabilityPrecheckRejection, DeviceExecutor
from lagrange_os.harness.devices.contracts import DeviceGrantDenied
from lagrange_os.harness.devices.interfaces import (
    RuntimeCapabilityRequest,
    RuntimeCapabilityResponse,
    RuntimeDeviceInterface,
)
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
    apply_operation_update,
)
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control import DeviceLease, RecoveryDispatch
from lagrange_os.runtime.operations.invocations import InvocationOwner
from lagrange_os.world_state import ObservationSink, ScopedWorldStateReader

from ._device_bridge_helpers import _operation_status_update_from_device_result
from ._device_scope import _RunDeviceScope


@dataclass(frozen=True)
class RuntimeDeviceExecutorAdapter:
    """An unbound selection or one immutable, original physical invocation.

    Preparation returns a separate bound adapter. Stop and query use that
    original request/context without reading storage or discovering new handles.
    """

    executor: DeviceExecutor
    root_run_id: str
    run_id: str
    scope: _RunDeviceScope
    diagnostics: RuntimeDiagnostics
    is_connected: Callable[[], bool]
    publish_device_facts: Callable[[], None]
    allowed_capabilities: frozenset[str] | None = None
    recovery_source: DeviceLease | None = None
    recovery_of: str | None = None
    recovery_capability: str | None = None
    operation: OperationRef | None = None
    original_request: CapabilityRequest | None = None
    original_context: DeviceOperationContext | None = None
    resource_ids: tuple[str, ...] = ()

    @property
    def device_id(self) -> str:
        """Return the selected physical identity."""
        return self.executor.device_id

    @property
    def dispatch_epoch(self) -> int | None:
        """Return only this original binding's epoch."""
        return None if self.operation is None else self.operation.dispatch_epoch

    def prepare_operation(
        self,
        operation: OperationRef,
        action_id: str,
        *,
        request: RuntimeCapabilityRequest,
        world_state: ScopedWorldStateReader,
        observations: ObservationSink,
    ) -> tuple[OperationRef, RuntimeDeviceInterface]:
        """Freeze physical identity before the caller reserves and commits dispatch."""
        if self.operation is not None:
            raise RuntimeContractError(
                "device.execution.already_bound", "Adapter is already bound."
            )
        if (
            operation.kind != "device"
            or operation.run_id != self.run_id
            or operation.status != "pending"
            or not action_id
        ):
            raise RuntimeContractError(
                "device.execution.identity_invalid", "Invalid original operation."
            )
        if operation.device_id is not None or operation.dispatch_epoch is not None:
            raise RuntimeContractError(
                "device.execution.already_bound", "Operation is already bound."
            )
        if request.run_id != self.run_id or request.action_id != action_id:
            raise RuntimeContractError(
                "device.execution.identity_invalid", "Request scope conflicts."
            )
        self._require_capability_grant(
            request.capability, action_id=action_id, operation_id=operation.operation_id
        )
        lease = self.scope.control.devices.device_snapshot(self.device_id)
        if lease is None or not self.is_connected():
            raise RuntimeContractError("device.connection.unavailable", "Device is disconnected.")
        recovery = None
        if self.recovery_of is not None:
            if (
                operation.recovery_of != self.recovery_of
                or self.recovery_source != lease
                or request.capability != self.recovery_capability
            ):
                raise RuntimeContractError(
                    "device.recovery.stale", "Original device authority changed."
                )
            recovery = RecoveryDispatch(
                (self.run_id, self.recovery_of),
                lease.dispatch_epoch,
                lease.fence_revision,
                operation.operation_id,
            )
        dispatched = self.scope.control.devices.next_device_dispatch(
            lease, run_id=self.run_id, recovery=recovery
        )
        if dispatched is None:
            raise RuntimeContractError(
                "device.execution.unavailable", "Device dispatch is not permitted."
            )
        bound = replace(
            operation, device_id=self.device_id, dispatch_epoch=dispatched.dispatch_epoch
        )
        execution = CapabilityExecutionContext(
            root_run_id=self.root_run_id,
            run_id=self.run_id,
            action_id=action_id,
            operation_id=bound.operation_id,
            dispatch_epoch=dispatched.dispatch_epoch,
        )
        original_request = CapabilityRequest(
            capability=request.capability,
            params=deep_copy_contract_value(request.params),
            constraints=deep_copy_contract_value(request.constraints),
            timeout_s=request.timeout_s,
            idempotency_key=request.idempotency_key,
            execution=execution,
        )
        context = self.scope.create_context(bound, original_request, world_state, observations)
        return bound, replace(
            self,
            operation=bound,
            original_request=original_request,
            original_context=context,
            resource_ids=dispatched.resource_ids,
        )

    def _require_capability_grant(
        self, capability: str, *, action_id: str, operation_id: str
    ) -> None:
        if self.allowed_capabilities is None or capability in self.allowed_capabilities:
            return
        stage = "device_preparation"
        error = StructuredError(
            "device.scope.capability_denied",
            "Capability is outside the grant.",
            source="runtime",
            details={"capability": capability, "stage": stage},
        )
        self.diagnostics.emit(
            self.run_id,
            "decision_review_denied",
            {
                "action_id": action_id,
                "device_id": self.device_id,
                "operation_id": operation_id,
                "operation_name": capability,
                "stage": stage,
                "error_code": error.code,
            },
        )
        raise DeviceGrantDenied(error)

    def invoke_capability(
        self,
        request: RuntimeCapabilityRequest,
        *,
        world_state: ScopedWorldStateReader,
        observations: ObservationSink,
    ) -> RuntimeCapabilityResponse:
        """Call the original handle after the outer execution scope claims dispatch."""
        operation, original, context = self._original()
        assert original.execution is not None
        if not any(
            isinstance(call.request.control_handle, InvocationOwner)
            and call.request.control_handle.provider is self
            and call.dispatched
            and not call.returned
            for call in self.scope.control.calls.invocations(self.run_id)
        ):
            raise RuntimeContractError(
                "device.execution.not_admitted", "Original dispatch was not claimed."
            )
        self.scope.bind_operation(operation)
        if request.operation != operation or request.action_id != original.execution.action_id:
            raise RuntimeContractError(
                "device.execution.identity_invalid", "Invocation binding changed."
            )
        if (
            request.capability != original.capability
            or request.params != original.params
            or request.constraints != original.constraints
            or request.timeout_s != original.timeout_s
            or request.idempotency_key != original.idempotency_key
        ):
            raise RuntimeContractError(
                "device.execution.request_changed", "Original request changed."
            )
        try:
            result = self.executor.execute_capability_request(
                original,
                world_state=world_state,
                observations=observations,
                operation_context=context,
            )
        except DeviceOperationObservationError as error:
            record = OperationRecord(
                ref=replace(operation, status="unknown"),
                error=error.diagnostic,
                settlement_basis="local_uncertainty",
            )
        else:
            record = _resolve_device_record(operation, result, context, request.results)
        self.publish_device_facts()
        return self._response_from_record(record)

    def get_operation(
        self,
        operation_id: str,
        *,
        world_state: ScopedWorldStateReader,
        observations: ObservationSink,
    ) -> OperationStatusUpdate:
        """Query only the original handle; the caller owns the Control query lease."""
        operation, request, context = self._original(operation_id)
        result = self.executor.get_operation(
            operation_id,
            request=request,
            operation_context=context,
            world_state=world_state,
            observations=observations,
        )
        return _operation_status_update_from_device_result(result, operation=operation)

    def cancel_operation(
        self, operation_id: str, reason: str | None = None
    ) -> OperationStatusUpdate:
        """Stop the exact original binding without a storage read."""
        operation, request, context = self._original(operation_id)
        result = self.executor.cancel_operation(
            operation_id,
            reason,
            request=request,
            operation_context=context,
        )
        return _operation_status_update_from_device_result(result, operation=operation)

    def _original(
        self,
        operation_id: str | None = None,
    ) -> tuple[OperationRef, CapabilityRequest, DeviceOperationContext]:
        if self.operation is None or self.original_request is None or self.original_context is None:
            raise RuntimeContractError(
                "device.execution.not_bound", "Prepare original operation first."
            )
        if operation_id is not None and operation_id != self.operation.operation_id:
            raise RuntimeContractError(
                "device.execution.identity_invalid", "Foreign operation identity."
            )
        return self.operation, self.original_request, self.original_context

    @staticmethod
    def _response_from_record(record: OperationRecord) -> RuntimeCapabilityResponse:
        error = record.error
        if record.ref.status not in {"pending", "succeeded"} and error is None:
            error = StructuredError(
                code="device.operation.outcome_unknown",
                message="Device outcome is unconfirmed.",
                source="runtime.device",
            )
        return RuntimeCapabilityResponse(
            success=record.ref.status in {"pending", "succeeded"},
            data=dict(record.result),
            operation_id=record.ref.operation_id,
            operation_record=record,
            error=None if record.ref.status in {"pending", "succeeded"} else error,
        )


def _resolve_device_record(
    operation: OperationRef,
    result: object,
    context: DeviceOperationContext,
    results_port: object | None,
) -> OperationRecord:
    from lagrange_os.device_api.contracts import CapabilityResult

    if isinstance(result, CapabilityPrecheckRejection):
        return OperationRecord(
            ref=replace(operation, status="failed"),
            error=result.error,
            outcome="none",
            settlement_basis="local_precheck_rejected",
        )
    assert isinstance(result, CapabilityResult)
    update = _operation_status_update_from_device_result(result, operation=operation)
    get_confirmed = getattr(context, "confirmed_record", None)
    confirmed = get_confirmed() if callable(get_confirmed) else None
    if isinstance(confirmed, OperationRecord):
        transition = apply_operation_update(confirmed, update)
        if transition.status in {"duplicate", "stale"}:
            mark_reported = getattr(results_port, "mark_operation_reported", None)
            if callable(mark_reported):
                mark_reported(confirmed)
            return confirmed
        if transition.status == "applied":
            return transition.record
    return apply_operation_update(OperationRecord(ref=operation), update).record
