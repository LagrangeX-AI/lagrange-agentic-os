"""Recovery evidence associations and derived planner input."""

from __future__ import annotations

from dataclasses import dataclass
from re import fullmatch
from typing import Literal

from lagrange_os.common.time import normalize_iso
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.operations.contracts import OperationRecord, OperationRef
from lagrange_os.harness.operations.effect_verification import DeviceEffectVerification


@dataclass(frozen=True)
class ExecutionRestriction:
    """Read-only description of an owner-enforced execution restriction."""

    source_id: str
    scope: Literal["run", "device", "tool", "capability"]
    target_id: str
    reason: str
    release_evidence: str | None = None

    def __post_init__(self) -> None:
        for name in ("source_id", "target_id", "reason"):
            _require_non_empty(getattr(self, name), f"ExecutionRestriction.{name}")
        if self.scope not in {"run", "device", "tool", "capability"}:
            raise ValueError(f"Unsupported ExecutionRestriction.scope: {self.scope}")


@dataclass(frozen=True)
class RecoveryContext:
    """Derived anomaly and restriction input; never an execution permission."""

    anomalies: tuple[AnomalyReport, ...] = ()
    affected_operation_records: tuple[OperationRecord, ...] = ()
    blocked_device_ids: tuple[str, ...] = ()
    execution_restrictions: tuple[ExecutionRestriction, ...] = ()

    def __post_init__(self) -> None:
        _require_unique_values(
            tuple(report.anomaly_id for report in self.anomalies),
            "RecoveryContext.anomalies",
        )
        _require_unique_operation_records(
            self.affected_operation_records,
            "RecoveryContext.affected_operation_records",
        )
        _require_unique_values(
            self.blocked_device_ids,
            "RecoveryContext.blocked_device_ids",
        )


@dataclass(frozen=True)
class RecoveryHumanVerification:
    """Link a root-owned human task to exactly one physical execution."""

    request_id: str
    operation_id: str
    target: OperationRef
    generation: int = 0
    deadline_at: str | None = None
    kind: Literal["stop_verification", "effect_verification"] = "stop_verification"
    target_digest: str | None = None
    fence_revision: int | None = None
    question: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.request_id, "request_id")
        _require_non_empty(self.operation_id, "operation_id")
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("Verification generation must be nonnegative.")
        if self.deadline_at is not None:
            object.__setattr__(
                self,
                "deadline_at",
                normalize_iso(self.deadline_at, "RecoveryHumanVerification.deadline_at"),
            )
        if self.target.device_id is None:
            raise ValueError("Stop verification requires a device execution identity.")
        if self.kind not in {"stop_verification", "effect_verification"}:
            raise ValueError("Unsupported recovery verification purpose.")
        if self.kind == "effect_verification":
            if (
                self.target_digest is None
                or fullmatch(r"[0-9a-f]{64}", self.target_digest) is None
                or type(self.fence_revision) is not int
                or self.fence_revision < 0
                or not self.question
                or self.deadline_at is None
            ):
                raise ValueError("Effect verification requires its original evidence and limit.")
        elif any(
            value is not None for value in (self.target_digest, self.fence_revision, self.question)
        ):
            raise ValueError("Effect association fields cannot authorize stop verification.")


@dataclass(frozen=True)
class DeviceEffectVerificationStatus:
    """Canonical answer acceptance, separate from the original provider outcome and admission."""

    association: RecoveryHumanVerification
    disposition: Literal["pending", "accepted", "unconfirmed", "expired", "rejected"]
    outcome: Literal["completed", "not_completed", "unconfirmed"] | None = None
    proof: DeviceEffectVerification | None = None


def _require_unique_values(values: tuple[str, ...], field_name: str) -> None:
    for value in values:
        _require_non_empty(value, field_name)
    if len(set(values)) != len(values):
        raise ValueError(f"{field_name} must be unique.")


def _require_unique_operation_records(
    records: tuple[OperationRecord, ...],
    field_name: str,
) -> None:
    identities = tuple((record.ref.run_id, record.ref.operation_id) for record in records)
    if len(set(identities)) != len(identities):
        raise ValueError(f"{field_name} must be unique.")


def _require_non_empty(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")
