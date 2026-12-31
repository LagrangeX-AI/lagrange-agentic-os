"""Pure recovery evidence decisions; no gates, timers, storage or provider calls."""

from __future__ import annotations

from typing import Literal

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.harness.anomalies.contracts import AnomalyReport


def anomaly_source(report: AnomalyReport) -> tuple[str | None, ...]:
    """The immutable producer identity, independent of observation revision and location."""
    return report.origin, report.source_id, report.run_id, report.action_id, report.operation_id


def arbitrate_anomaly(
    previous: AnomalyReport | None, report: AnomalyReport
) -> Literal["accepted", "duplicate", "stale", "rejected"]:
    """Order one producer's source revisions, comparing exact same-revision content."""
    if previous is None:
        return "accepted"
    if anomaly_source(previous) != anomaly_source(report):
        return "rejected"
    if report.revision < previous.revision:
        return "stale"
    if report.revision == previous.revision:
        return (
            "duplicate"
            if stable_json_hash(to_json_dict(previous)) == stable_json_hash(to_json_dict(report))
            else "rejected"
        )
    return "accepted"
