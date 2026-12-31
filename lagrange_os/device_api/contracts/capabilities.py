"""Typed Device API capability contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal, Mapping, Protocol, runtime_checkable

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.operation_evidence import OperationSourceEvidence
from lagrange_os.common.serialization import assert_json_safe

CapabilityRiskLevel = Literal["low", "medium", "high", "critical"]
CapabilityOutcome = Literal["none", "complete", "partial", "unknown"]
CapabilityExecutionMode = Literal["sync", "async", "sync_or_async"]
CapabilityExecutionState = Literal[
    "pending",
    "running",
    "succeeded",
    "failed",
    "cancelled",
    "timed_out",
    "unknown",
]

_EXECUTION_MODES = {"sync", "async", "sync_or_async"}
_RISK_LEVELS = {"low", "medium", "high", "critical"}
_EXECUTION_STATES = {
    "pending",
    "running",
    "succeeded",
    "failed",
    "cancelled",
    "timed_out",
    "unknown",
}


@dataclass(frozen=True)
class CapabilityExecutionContext:
    """Runtime identity attached to one physical capability dispatch."""

    root_run_id: str
    run_id: str
    action_id: str
    operation_id: str
    dispatch_epoch: int

    def __post_init__(self) -> None:
        for field_name in ("root_run_id", "run_id", "action_id", "operation_id"):
            _require_non_empty(
                getattr(self, field_name),
                f"CapabilityExecutionContext.{field_name}",
            )
        if self.dispatch_epoch <= 0:
            raise ValueError("CapabilityExecutionContext.dispatch_epoch must be positive.")


@dataclass(frozen=True)
class CapabilitySpec:
    """Canonical Device API capability metadata consumed by Runtime and governance."""

    name: str
    description: str
    input_schema: Mapping[str, object]
    output_schema: Mapping[str, object] = field(default_factory=dict)
    execution_mode: CapabilityExecutionMode = "sync"
    risk_level: CapabilityRiskLevel = "low"
    supported_profiles: tuple[str, ...] = ("dry-run", "eval", "simulation")
    requires_approval: bool = False
    max_timeout_s: float | None = None
    idempotency_required: bool = False
    kind: str | None = None
    concurrency: Literal["exclusive", "read_only"] = "exclusive"
    requires_motion_admission: bool = False

    def __post_init__(self) -> None:
        _require_non_empty(self.name, "CapabilitySpec.name")
        _require_non_empty(self.description, "CapabilitySpec.description")
        _validate_literal(
            self.execution_mode,
            _EXECUTION_MODES,
            "CapabilitySpec.execution_mode",
        )
        _validate_literal(self.risk_level, _RISK_LEVELS, "CapabilitySpec.risk_level")
        _validate_literal(
            self.concurrency, {"exclusive", "read_only"}, "CapabilitySpec.concurrency"
        )
        if self.kind is not None:
            _validate_literal(
                self.kind,
                {"cache_read", "active_query", "passive_wait", "business_write", "physical_action"},
                "CapabilitySpec.kind",
            )
        if self.concurrency == "read_only" and self.kind not in {"cache_read", "active_query"}:
            raise ValueError("Only a described read may share a device.")
        _validate_positive_timeout(self.max_timeout_s, "max_timeout_s")
        assert_json_safe(self.input_schema)
        assert_json_safe(self.output_schema)
        _string_tuple(self.supported_profiles, "supported_profiles")


@dataclass(frozen=True)
class CapabilityRequest:
    """Governed request to execute one Device API capability."""

    capability: str
    params: Mapping[str, object] = field(default_factory=dict)
    constraints: Mapping[str, object] = field(default_factory=dict)
    timeout_s: float | None = None
    idempotency_key: str | None = None
    execution: CapabilityExecutionContext | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.capability, "CapabilityRequest.capability")
        _validate_positive_timeout(self.timeout_s, "timeout_s")
        if self.idempotency_key is not None:
            _require_non_empty(self.idempotency_key, "CapabilityRequest.idempotency_key")
        assert_json_safe(self.params)
        assert_json_safe(self.constraints)


@dataclass(frozen=True)
class CapabilityResult:
    """Snapshot returned by capability execution, an explicit query, or cancellation.

    stop_confirmed proves this dispatch cannot continue or resume physical work.
    Missing confirmation is distinct from an explicit negative report.
    """

    state: CapabilityExecutionState
    operation_id: str | None = None
    result: Mapping[str, object] = field(default_factory=dict)
    progress: Mapping[str, object] = field(default_factory=dict)
    error: StructuredError | None = None
    outcome: CapabilityOutcome | None = None
    updated_at: str | None = None
    stop_confirmed: bool | None = None
    source_evidence: OperationSourceEvidence | None = None

    def __post_init__(self) -> None:
        _validate_literal(
            self.state,
            _EXECUTION_STATES,
            "CapabilityResult.state",
        )
        if self.error is not None and not isinstance(self.error, StructuredError):
            raise TypeError("CapabilityResult.error must be StructuredError.")
        if self.state in ("pending", "running") and self.operation_id is None:
            raise ValueError(f"CapabilityResult.state={self.state} requires operation_id.")
        if self.state in ("pending", "running") and self.error is not None:
            raise ValueError(f"CapabilityResult.state={self.state} cannot include error.")
        if self.state in ("pending", "running") and self.result:
            raise ValueError(f"CapabilityResult.state={self.state} cannot include result.")
        if self.state == "succeeded" and self.error is not None:
            raise ValueError("CapabilityResult.state=succeeded cannot include error.")
        if self.state in ("failed", "timed_out") and self.error is None:
            raise ValueError(f"CapabilityResult.state={self.state} requires StructuredError.")
        if self.state in ("cancelled", "timed_out", "unknown") and self.operation_id is None:
            raise ValueError(f"CapabilityResult.state={self.state} requires operation_id.")
        if self.operation_id is not None:
            _require_non_empty(self.operation_id, "CapabilityResult.operation_id")
        if self.updated_at is not None:
            _require_non_empty(self.updated_at, "CapabilityResult.updated_at")
        if self.outcome not in {None, "none", "complete", "partial", "unknown"}:
            raise ValueError(f"Unsupported CapabilityResult.outcome: {self.outcome}")
        if self.stop_confirmed is not None and not isinstance(self.stop_confirmed, bool):
            raise TypeError("CapabilityResult.stop_confirmed must be bool or None.")
        assert_json_safe(self.result)
        assert_json_safe(self.progress)


@runtime_checkable
class CapabilitySafetyHook(Protocol):
    """Capability-local safety hook for typed Device API requests."""

    def validate(self, request: CapabilityRequest) -> None:
        """Reject requests that violate this safety policy."""
        raise NotImplementedError


def _require_non_empty(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")


def _validate_literal(value: str, allowed: set[str], field_name: str) -> None:
    if value not in allowed:
        raise ValueError(f"Unsupported {field_name}: {value}")


def _validate_positive_timeout(value: float | None, field_name: str) -> None:
    if value is not None and (not isfinite(value) or value <= 0):
        raise ValueError(f"{field_name} must be finite and greater than 0.")


def _string_tuple(value: tuple[str, ...], field_name: str) -> None:
    if not isinstance(value, tuple) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"CapabilitySpec.{field_name} must be a tuple of non-empty strings.")
