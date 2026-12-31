"""Original ingress ordering and bounded control responsibility values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class IsolationSource:
    """Original receipt key and, for a device-owned reservation, its release route."""

    key: str
    hold_id: str | None = None


@dataclass(frozen=True)
class IsolationRelease:
    """One operator request for the original causes of one device fence."""

    isolation_id: str
    request_id: str
    state: Literal["pending", "send_failed", "rejected"]
    sources: tuple[IsolationSource, ...]


@dataclass(frozen=True)
class AnomalyMetadata:
    """Actual local physical containment and its original source scope."""

    revision: int
    identity_digest: str
    containment_digest: str
    run_id: str | None
    device_ids: tuple[str, ...]
    affected_root_run_ids: tuple[str, ...] = ()
    affected_operations: tuple[tuple[str, str, str, int], ...] = ()
    affected_run_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class OperationEvidence:
    """Eligibility summary of one confirmed original Operation, without its body."""

    run_id: str
    operation_id: str
    committed_revision: int
    source_revision: int | None
    error_digest: str | None
    device_id: str | None
    dispatch_epoch: int | None
    stopped_business_failure: bool


BudgetPurpose = Literal["recovery", "cleanup"]


@dataclass(frozen=True)
class ControlBudget:
    """A fixed original bound; generations and repeated close never renew it."""

    budget_id: str
    scope_id: str
    purpose: BudgetPurpose
    started_at: str
    deadline_at: str
    attempt_limit: int
    attempts: int = 0
    deadline_delivered: bool = False
