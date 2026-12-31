"""Original anomaly handoff values; canonical lookup belongs to the storage provider."""

from dataclasses import dataclass

from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.runtime.anomalies.contracts import AnomalyReportResult


@dataclass(frozen=True)
class AnomalyIngestOutcome:
    """One confirmed fact notification, not a second anomaly index or recovery aggregate."""

    result: AnomalyReportResult
    report: AnomalyReport
    root_run_id: str | None
    generation: int | None
    business_feedback: bool = False
