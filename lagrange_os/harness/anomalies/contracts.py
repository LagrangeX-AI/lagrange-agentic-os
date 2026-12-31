"""Provider-neutral anomaly facts consumed by AgentRuntime."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.time import normalize_iso

AnomalyOrigin = Literal["device", "environment"]
AnomalyState = Literal["open", "closed"]


@dataclass(frozen=True)
class AnomalyReport:
    """One ordered observation of an open or closed anomaly."""

    anomaly_id: str
    revision: int
    origin: AnomalyOrigin
    source_id: str
    observed_at: str
    state: AnomalyState
    error: StructuredError | None
    run_id: str | None = None
    action_id: str | None = None
    operation_id: str | None = None
    affected_device_ids: tuple[str, ...] = ()
    rejected_release_request_id: str | None = field(default=None, metadata={"omit_none": True})

    @property
    def device_owned_hold(self) -> bool:
        """The binding owns this reservation even after the initiating Run retires."""
        return (
            self.origin == "device"
            and self.run_id is None
            and self.operation_id is None
            and self.action_id is None
            and self.error is not None
            and self.error.code == "device.operation_hold"
        )

    def __post_init__(self) -> None:
        _require_non_empty(self.anomaly_id, "AnomalyReport.anomaly_id")
        if type(self.revision) is not int or self.revision <= 0:
            raise ValueError("AnomalyReport.revision must be positive.")
        if self.origin not in {"device", "environment"}:
            raise ValueError(f"Unsupported AnomalyReport.origin: {self.origin}")
        _require_non_empty(self.source_id, "AnomalyReport.source_id")
        object.__setattr__(
            self, "observed_at", normalize_iso(self.observed_at, "AnomalyReport.observed_at")
        )
        if self.state not in {"open", "closed"}:
            raise ValueError(f"Unsupported AnomalyReport.state: {self.state}")
        if self.state == "open" and self.error is None:
            raise ValueError("AnomalyReport open report requires error.")
        for field_name in ("run_id", "action_id", "operation_id"):
            value = getattr(self, field_name)
            if value is not None:
                _require_non_empty(value, f"AnomalyReport.{field_name}")
        if self.rejected_release_request_id is not None:
            _require_non_empty(self.rejected_release_request_id, "rejected_release_request_id")
            if not self.device_owned_hold:
                raise ValueError("Only an operation hold can reject a release.")
        _validate_device_ids(self.affected_device_ids)
        if self.origin == "device" and len(self.affected_device_ids) != 1:
            raise ValueError("AnomalyReport device report must affect exactly one Device.")


def _validate_device_ids(device_ids: tuple[str, ...]) -> None:
    for device_id in device_ids:
        _require_non_empty(device_id, "AnomalyReport.affected_device_ids")
    if len(set(device_ids)) != len(device_ids):
        raise ValueError("AnomalyReport.affected_device_ids must be unique.")


def _require_non_empty(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")
