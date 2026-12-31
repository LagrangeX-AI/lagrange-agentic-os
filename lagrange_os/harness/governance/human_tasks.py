"""Human-task request and provider contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Protocol, runtime_checkable

from lagrange_os.common.serialization import freeze_json_mapping
from lagrange_os.common.time import normalize_iso
from lagrange_os.harness.operations.contracts import OperationStatusUpdate
from lagrange_os.harness.operations.results import OperationResultReporter

HumanTaskKind = Literal["guidance", "approval", "stop_verification", "effect_verification"]

_HUMAN_TASK_KINDS = {"guidance", "approval", "stop_verification", "effect_verification"}


@dataclass(frozen=True)
class _TaskRequest:
    """Common submission identity for approvals and human interactions.

    operation_id is the OS Operation identity; request_id identifies the submission.
    A backend's private task ID belongs only in the provider's mapping.
    If supplied, deadline_at is an absolute deadline normalized to the OS time
    contract. Invalid timestamps raise TypeError or ValueError. An unspecified
    deadline is omitted from the JSON request.
    """

    request_id: str
    operation_id: str
    kind: HumanTaskKind
    run_id: str
    reason: str
    payload: Mapping[str, object] = field(default_factory=dict)
    correlation_id: str | None = None
    deadline_at: str | None = field(default=None, metadata={"omit_none": True})

    def __post_init__(self) -> None:
        _require_non_empty(self.request_id, "HumanTaskRequest.request_id")
        _require_non_empty(self.operation_id, "HumanTaskRequest.operation_id")
        _require_non_empty(self.run_id, "HumanTaskRequest.run_id")
        _require_non_empty(self.reason, "HumanTaskRequest.reason")
        _validate_kind(self.kind, _HUMAN_TASK_KINDS, "HumanTaskRequest.kind")
        _validate_optional_non_empty(self.correlation_id, "correlation_id")
        object.__setattr__(self, "payload", freeze_json_mapping(self.payload))
        if self.deadline_at is not None:
            object.__setattr__(
                self, "deadline_at", normalize_iso(self.deadline_at, "HumanTaskRequest.deadline_at")
            )


@dataclass(frozen=True)
class ApprovalRequest(_TaskRequest):
    """Immutable governance input, before a route or a human prompt exists."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.kind != "approval":
            raise ValueError("Approval requires the original approval Operation.")


@dataclass(frozen=True)
class HumanTaskRequest(_TaskRequest):
    """An interaction to present to a human, identified by its original Operation."""


@dataclass(frozen=True)
class HumanTaskResponse:
    """Accepted submission echoing the Runtime-owned Operation identity.

    Deterministic providers (such as ``SimulationApproval``) may supply an
    optional synchronous ``outcome`` (``OperationStatusUpdate`` with the
    original ``kind`` and ``operation_id``) to return a terminal
    result directly from ``submit_task()`` without entering an asynchronous
    ``waiting`` pause. Raises ``TypeError`` or ``ValueError`` if ``operation_id``
    is blank or ``outcome`` violates the original submission contract.
    """

    operation_id: str
    outcome: OperationStatusUpdate | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.operation_id, "HumanTaskResponse.operation_id")
        if self.outcome is not None:
            if not isinstance(self.outcome, OperationStatusUpdate):
                raise TypeError("HumanTaskResponse.outcome must be OperationStatusUpdate.")
            if self.outcome.operation_id != self.operation_id:
                raise ValueError(
                    "HumanTaskResponse.outcome must match HumanTaskResponse.operation_id."
                )
            if self.outcome.kind not in {"approval", "human_task"}:
                raise ValueError("The outcome must identify an approval or human task.")


@runtime_checkable
class HumanTaskProvider(Protocol):
    """Singleton provider for guidance, approval and execution stop verification.

    Every public operation ID is allocated by Runtime, never by the backend.
    Providers own backend-ID mappings and idempotent submission of the same request.
    """

    def submit_task(
        self, request: ApprovalRequest | HumanTaskRequest, *, results: OperationResultReporter
    ) -> HumanTaskResponse:
        """Submit idempotently and echo request.operation_id in the response.

        Retrying the same request must reuse the backend task and OS identity.
        Conflicting reuse of a request identity must fail, not create another task.
        Keep backend IDs private, including after a lost submission response.
        """

        ...

    def get_operation(self, operation_id: str) -> OperationStatusUpdate:
        """Query by Runtime operation ID and return the original ID and Operation kind."""

        ...

    def cancel_operation(
        self,
        operation_id: str,
        reason: str | None = None,
    ) -> OperationStatusUpdate:
        """Cancel by Runtime operation ID and return the original ID and Operation kind.

        Cancelling a verification task does not confirm that the device has stopped.
        """

        ...


def _require_non_empty(value: object, field_name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    if not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")


def _validate_optional_non_empty(value: object | None, field_name: str) -> None:
    if value is not None:
        _require_non_empty(value, field_name)


def _validate_kind(value: str, allowed: set[str], field_name: str) -> None:
    if value not in allowed:
        raise ValueError(f"Unsupported {field_name}: {value}")


@dataclass(frozen=True)
class StopVerificationResult:
    """Human evidence for a Runtime-associated old execution, never free-text inference."""

    request_id: str
    verdict: Literal["stopped", "unconfirmed"]
    verifier_id: str
    verified_at: str
    reason: str

    def __post_init__(self) -> None:
        for name in ("request_id", "verifier_id", "verified_at", "reason"):
            _require_non_empty(getattr(self, name), f"StopVerificationResult.{name}")
        _validate_kind(self.verdict, {"stopped", "unconfirmed"}, "verdict")
        normalized = normalize_iso(self.verified_at, "StopVerificationResult.verified_at")
        object.__setattr__(self, "verified_at", normalized)

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> StopVerificationResult:
        """Validate the structured provider result before applying recovery semantics."""

        values: dict[str, str] = {}
        for name in ("request_id", "verdict", "verifier_id", "verified_at", "reason"):
            value = payload.get(name)
            if not isinstance(value, str):
                raise TypeError(f"StopVerificationResult.{name} must be a string.")
            values[name] = value
        verdict = values["verdict"]
        if verdict not in {"stopped", "unconfirmed"}:
            raise ValueError("Unsupported stop verification verdict.")
        return cls(
            request_id=values["request_id"],
            verdict="stopped" if verdict == "stopped" else "unconfirmed",
            verifier_id=values["verifier_id"],
            verified_at=values["verified_at"],
            reason=values["reason"],
        )
