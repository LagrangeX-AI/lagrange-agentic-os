"""DeviceExecutor execution entry for one executable device instance."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from lagrange_os.device_api.contracts import (
    CapabilityRequest,
    CapabilityResult,
    CapabilitySafetyHook,
    CapabilitySpec,
    DeviceInstanceSpec,
    DeviceOperationContext,
    DeviceOperationObservationError,
    GenericCapabilityPhysical,
)
from lagrange_os.device_api.execution._capability_dispatch import (
    CapabilityPrecheckRejection,
    capability_contract_failure,
    raise_observation_error,
    validate_capability_request_against_spec,
)
from lagrange_os.device_api.tracing import operation_trace_context
from lagrange_os.world_state import ObservationSink, ScopedWorldStateReader


class DeviceExecutor:
    """Executable view of one device instance.

    The executor is the natural execution entry for multi-robot planning:
    Runtime can select an executor from topology facts, inspect its
    capabilities, then execute typed capability requests through the Device API
    boundary.
    """

    def __init__(
        self,
        spec: DeviceInstanceSpec,
        capabilities: tuple[CapabilitySpec, ...],
        physical: object,
        safety_hooks: tuple[CapabilitySafetyHook, ...] = (),
    ) -> None:
        """Create an executable device entry from topology and a generic physical adapter."""
        if not isinstance(physical, GenericCapabilityPhysical):
            raise TypeError("Physical must implement GenericCapabilityPhysical.")
        self.device_id = spec.device_id
        self.safety_hooks = safety_hooks
        self._physical = physical
        self._capability_specs_by_name = {
            capability.name: capability for capability in capabilities
        }
        self._close_result: CapabilityResult | None = None

    def capability_names(self) -> tuple[str, ...]:
        """Return capability names exposed by this device."""
        return tuple(sorted(self._capability_specs_by_name))

    def execute_read_query(
        self, request: CapabilityRequest, *, operation_context: DeviceOperationContext
    ) -> CapabilityResult:
        """Execute a described read with the smaller Describe budget.

        Runtime supplies query-only authority after verifying the original binding.
        This entry does not grant ordinary device execution or any Stop operation.
        """
        if self._close_result is not None:
            return self._closed_failure(operation_context.execution.operation_id)
        bounded = self.prepare_read_query(request)
        return self._execute_generic(bounded, operation_context)

    def read_query_spec(self, capability: str) -> CapabilitySpec:
        """A diagnostic Tool never grants a write, motion admission or approval."""
        spec = self._capability_specs_by_name.get(capability)
        if (
            spec is None
            or spec.kind not in {"cache_read", "active_query"}
            or spec.requires_approval
            or spec.requires_motion_admission
        ):
            raise ValueError("Describe does not authorize an independent read query.")
        return spec

    def prepare_read_query(
        self, request: CapabilityRequest, *, source_operation_id: str | None = None
    ) -> CapabilityRequest:
        """Bind only empty inputs or the original Operation ID declared by the schema."""
        if request.constraints:
            raise ValueError("Read queries cannot add execution constraints.")
        spec = self.read_query_spec(request.capability)
        schema = spec.input_schema
        required = schema.get("required", ())
        params = request.params
        if schema.get("type", "object") != "object":
            raise ValueError("Read query requires an object schema.")
        if required:
            properties = schema.get("properties")
            field = (
                properties.get("source_operation_id") if isinstance(properties, Mapping) else None
            )
            if (
                required not in (["source_operation_id"], ("source_operation_id",))
                or not isinstance(field, Mapping)
                or field.get("type") != "string"
            ):
                raise ValueError("This query requires unsupported business parameters.")
            if source_operation_id is not None:
                if params:
                    raise ValueError("Only the original operation can supply query parameters.")
                params = {"source_operation_id": source_operation_id}
            source = params.get("source_operation_id")
            if (
                set(params) != {"source_operation_id"}
                or not isinstance(source, str)
                or not source
                or any(character.isspace() for character in source)
                or len(source) < field.get("minLength", 0)
                or len(source) > field.get("maxLength", len(source))
            ):
                raise ValueError("Invalid original source operation.")
        elif params:
            raise ValueError("This read query has no original source parameter.")
        timeout = min(request.timeout_s or 15, spec.max_timeout_s or 15, 15)
        bounded = replace(request, params=params, timeout_s=timeout)
        failure = validate_capability_request_against_spec(request=bounded, spec=spec)
        if failure is not None:
            raise ValueError("Read query violates the described capability contract.")
        self.validate_capability_request(bounded)
        return bounded

    def validate_capability_request(self, request: CapabilityRequest) -> None:
        """Validate a typed capability request before executing it."""
        if request.capability not in self._capability_specs_by_name:
            raise ValueError(
                f"{self.device_id}.Capability does not expose '{request.capability}'. "
                f"Known: {', '.join(self.capability_names())}"
            )
        for hook in self.safety_hooks:
            hook.validate(request)

    def execute_capability_request(
        self,
        request: CapabilityRequest,
        *,
        world_state: ScopedWorldStateReader,
        observations: ObservationSink,
        operation_context: DeviceOperationContext | None = None,
    ) -> CapabilityResult:
        """Execute a governed request with its original Runtime operation context.

        Local submission/receipt failure raises DeviceOperationObservationError;
        a known precheck rejection returns a failed result without physical effect.
        """
        if self._close_result is not None:
            return self._closed_failure()
        spec = self._capability_specs_by_name.get(request.capability)
        contract_failure = validate_capability_request_against_spec(
            request=request,
            spec=spec,
        )
        if contract_failure is not None:
            return contract_failure
        try:
            self.validate_capability_request(request)
        except Exception as exc:
            return capability_contract_failure(
                code="device.capability.execution_failed",
                message=str(exc),
            )
        return self._execute_generic(request, operation_context)

    def get_operation(
        self,
        operation_id: str,
        *,
        world_state: ScopedWorldStateReader,
        observations: ObservationSink,
        request: CapabilityRequest | None = None,
        operation_context: DeviceOperationContext | None = None,
    ) -> CapabilityResult:
        """Poll the original request; local failure raises DeviceOperationObservationError."""
        if self._close_result is not None:
            return self._closed_failure(operation_id)
        return self._query_generic(
            operation_id, request, operation_context, cancel=False, reason=None
        )

    def cancel_operation(
        self,
        operation_id: str,
        reason: str | None = None,
        *,
        request: CapabilityRequest | None = None,
        operation_context: DeviceOperationContext | None = None,
    ) -> CapabilityResult:
        """Cancel the original request; local failure raises DeviceOperationObservationError."""
        if self._close_result is not None:
            return self._closed_failure(operation_id)
        return self._query_generic(
            operation_id, request, operation_context, cancel=True, reason=reason
        )

    def _execute_generic(
        self,
        request: CapabilityRequest,
        context: DeviceOperationContext | None,
    ) -> CapabilityResult:
        if not self._valid_generic_context(request, context):
            return capability_contract_failure(
                code="device.operation.context_mismatch",
                message="Generic dispatch requires its original Runtime operation context.",
            )
        assert context is not None
        assert isinstance(self._physical, GenericCapabilityPhysical)
        try:
            with operation_trace_context(context.trace_context):
                result = self._physical.execute_capability(
                    self.device_id,
                    request,
                    operation_context=context,
                )
        except DeviceOperationObservationError:
            raise
        except Exception:
            raise_observation_error(
                operation_id=context.execution.operation_id,
                code="device.capability.execution_failed",
                message="Generic physical dispatch failed; outcome is unknown.",
            )
        if type(result) is CapabilityPrecheckRejection and result.error is not None:
            # This proof is valid only for the first submission, never for query or cancel.
            confirmed = getattr(context, "confirmed_record", None)
            if result == CapabilityPrecheckRejection.not_accepted(
                context.execution.operation_id, result.error
            ) and (not callable(confirmed) or confirmed() is None):
                return result
        return self._generic_result(context.execution.operation_id, result)

    def _query_generic(
        self,
        operation_id: str,
        request: CapabilityRequest | None,
        context: DeviceOperationContext | None,
        *,
        cancel: bool,
        reason: str | None,
    ) -> CapabilityResult:
        if (
            not self._valid_generic_context(request, context)
            or context is None
            or context.execution.operation_id != operation_id
        ):
            raise_observation_error(
                operation_id=operation_id,
                code="device.operation.context_mismatch",
                message="Generic query requires the original request and operation context.",
            )
        assert request is not None
        assert isinstance(self._physical, GenericCapabilityPhysical)
        try:
            with operation_trace_context(context.trace_context):
                if cancel:
                    result = self._physical.cancel_operation(
                        self.device_id,
                        request,
                        operation_context=context,
                        reason=reason,
                    )
                else:
                    result = self._physical.get_operation(
                        self.device_id,
                        request,
                        operation_context=context,
                    )
        except DeviceOperationObservationError:
            raise
        except Exception:
            raise_observation_error(
                operation_id=operation_id,
                code="device.operation.cancel_failed"
                if cancel
                else "device.operation.query_failed",
                message="Generic physical query failed; outcome is unknown.",
            )
        return self._generic_result(operation_id, result)

    def _valid_generic_context(
        self,
        request: CapabilityRequest | None,
        context: DeviceOperationContext | None,
    ) -> bool:
        return (
            request is not None
            and request.execution is not None
            and context is not None
            and bool(context.context_id.strip())
            and context.execution == request.execution
            and context.device_id == self.device_id
        )

    @staticmethod
    def _generic_result(operation_id: str, result: object) -> CapabilityResult:
        if not isinstance(result, CapabilityResult) or isinstance(
            result, CapabilityPrecheckRejection
        ):
            raise_observation_error(
                operation_id=operation_id,
                code="device.capability.invalid_result",
                message="Generic physical must return a typed CapabilityResult.",
            )
        if result.operation_id is None:
            raise_observation_error(
                operation_id=operation_id,
                code="device.operation.id_mismatch",
                message="Generic result must retain the original operation identity.",
            )
        return DeviceExecutor._operation_result(operation_id, result)

    def close(self) -> CapabilityResult:
        """Idempotently release resources owned by this Run-scoped executor."""

        if self._close_result is not None:
            return self._close_result
        self._close_result = CapabilityResult(state="succeeded")
        return self._close_result

    @staticmethod
    def _closed_failure(operation_id: str | None = None) -> CapabilityResult:
        if operation_id is not None:
            raise_observation_error(
                operation_id=operation_id,
                code="device.executor.closed",
                message="Device executor is already closed.",
            )
        return capability_contract_failure(
            code="device.executor.closed", message="Device executor is already closed."
        )

    @staticmethod
    def _operation_result(
        operation_id: str,
        result: CapabilityResult,
    ) -> CapabilityResult:
        if result.operation_id == operation_id:
            return result
        raise_observation_error(
            operation_id=operation_id,
            code="device.operation.id_mismatch",
            message="Physical returned a result for a different operation.",
        )
