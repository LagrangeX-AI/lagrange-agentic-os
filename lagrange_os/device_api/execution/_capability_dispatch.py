"""Capability request validation and operation failure results."""

from __future__ import annotations

from typing import NoReturn

from lagrange_os.common.errors import StructuredError
from lagrange_os.device_api.contracts import (
    CapabilityRequest,
    CapabilityResult,
    CapabilitySpec,
    DeviceOperationObservationError,
)


def validate_capability_request_against_spec(
    *,
    request: CapabilityRequest,
    spec: CapabilitySpec | None,
) -> CapabilityResult | None:
    """Return a typed precheck failure or None."""
    if spec is None:
        return None
    if spec.idempotency_required and request.idempotency_key is None:
        return capability_contract_failure(
            code="device.capability.idempotency_required",
            message=(
                f"Capability {request.capability} requires CapabilityRequest.idempotency_key."
            ),
        )
    if (
        request.timeout_s is not None
        and spec.max_timeout_s is not None
        and request.timeout_s > spec.max_timeout_s
    ):
        return capability_contract_failure(
            code="device.capability.timeout_exceeded",
            message=(
                f"Capability {request.capability} timeout_s exceeds "
                f"max_timeout_s={spec.max_timeout_s}."
            ),
        )
    return None


class CapabilityPrecheckRejection(CapabilityResult):
    """A local refusal by the original owner before any remote submission."""

    @classmethod
    def not_accepted(cls, operation_id: str, error: StructuredError) -> CapabilityPrecheckRejection:
        """For the original Submit owner only. Uncertain transport must raise instead."""
        return cls("failed", operation_id, outcome="none", error=error)


class CapabilityRemoteRejection(CapabilityResult):
    """The adapter verified a durable refusal against its original submission."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            not self.operation_id
            or self.state != "failed"
            or self.outcome != "none"
            or self.source_evidence is not None
            or self.stop_confirmed is not None
            or self.result
            or self.progress
            or self.updated_at is not None
        ):
            raise ValueError("A remote refusal cannot carry execution facts.")


def capability_contract_failure(*, code: str, message: str) -> CapabilityPrecheckRejection:
    """Create a capability failure before an operation is started."""
    return CapabilityPrecheckRejection(
        state="failed",
        error=StructuredError(code=code, message=message, source="device_api"),
        outcome="none",
    )


def raise_observation_error(*, operation_id: str, code: str, message: str) -> NoReturn:
    """Raise a local diagnostic without asserting a provider lifecycle outcome."""
    raise DeviceOperationObservationError(
        StructuredError(
            code=code, message=message, source="device_api", details={"operation_id": operation_id}
        )
    )
