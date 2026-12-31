"""Runtime-owned contracts for anomaly report outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lagrange_os.common.errors import StructuredError

ReportStatus = Literal["accepted", "duplicate", "stale", "rejected", "pending"]
LocationStatus = Literal["located", "unbound", "conflict"]


@dataclass(frozen=True)
class AnomalyReportResult:
    """Canonical acceptance or a durable Inbox entry awaiting its disposition."""

    anomaly_id: str
    report_status: ReportStatus
    location_status: LocationStatus | None = None
    run_id: str | None = None
    error: StructuredError | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.anomaly_id, "AnomalyReportResult.anomaly_id")
        if self.report_status not in {"accepted", "duplicate", "stale", "rejected", "pending"}:
            raise ValueError(f"Unsupported AnomalyReportResult.report_status: {self.report_status}")
        if self.location_status not in {None, "located", "unbound", "conflict"}:
            raise ValueError(
                f"Unsupported AnomalyReportResult.location_status: {self.location_status}"
            )
        if self.report_status == "rejected" and self.error is None:
            raise ValueError("AnomalyReportResult rejected result requires error.")
        if self.run_id is not None:
            _require_non_empty(self.run_id, "AnomalyReportResult.run_id")
            if self.location_status != "located":
                raise ValueError("AnomalyReportResult run_id requires located status.")
        if self.location_status == "located" and self.run_id is None:
            raise ValueError("AnomalyReportResult located status requires run_id.")


def _require_non_empty(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")
