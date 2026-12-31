"""Device-level telemetry contracts independent of task execution identity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

from lagrange_os.common.serialization import freeze_json_mapping, to_json_dict
from lagrange_os.world_state.observation import (
    MAX_SOURCE_GENERATION_ORDER,
    ObservationSource,
    observation_time,
)


def _normalized_timestamp(value: str) -> str:
    """Validate an accepted ISO timestamp and return its lossless UTC representation."""
    return observation_time(value, "Device state timestamp")


@dataclass(frozen=True)
class DeviceState:
    """Latest visible group with original source evidence and independent quality.

    Freshness describes age; validity describes whether the current group is
    usable. Missing/recovering/invalid groups cannot masquerade as a fresh older
    good value. An absent version/source/sample timestamp is explicit missing
    evidence, never filled from the local read time. Version is an opaque
    source-owned identity used for equality, not a global world clock.
    """

    data: Mapping[str, object]
    observed_at: str | None
    received_at: str | None
    freshness: Literal["fresh", "stale", "unknown"]
    validity: Literal["valid", "invalid", "missing", "recovering"] = "valid"
    reason: str | None = None
    sampled_at: str | None = None
    source: ObservationSource | None = None
    source_generation: str | None = None
    source_sequence: int | None = None
    schema_version: str | None = None
    version: str | None = None
    input_event_id: str | None = None
    source_generation_order: int | None = None

    def __post_init__(self) -> None:
        if self.freshness not in {"fresh", "stale", "unknown"}:
            raise ValueError("DeviceState.freshness is invalid.")
        if self.validity not in {"valid", "invalid", "missing", "recovering"}:
            raise ValueError("DeviceState.validity is invalid.")
        if self.freshness != "unknown" and self.observed_at is None:
            raise ValueError("Known freshness requires the original source observed_at.")
        if self.validity != "valid":
            if self.freshness == "fresh" or not self.reason:
                raise ValueError("Unavailable/invalid groups require a reason and cannot be fresh.")
            if self.data:
                raise ValueError("Unavailable/invalid groups cannot expose an older good value.")
        if self.source is not None and not isinstance(self.source, ObservationSource):
            raise TypeError("DeviceState.source must be an ObservationSource.")
        if self.source_sequence is not None and (
            type(self.source_sequence) is not int or self.source_sequence < 0
        ):
            raise ValueError("DeviceState.source_sequence must be nonnegative.")
        if self.source_generation_order is not None and (
            type(self.source_generation_order) is not int
            or not 1 <= self.source_generation_order <= MAX_SOURCE_GENERATION_ORDER
        ):
            raise ValueError("DeviceState.source_generation_order must be a positive int64.")
        for name in ("source_generation", "schema_version", "version", "input_event_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"DeviceState.{name} must be nonempty when present.")
        object.__setattr__(self, "data", freeze_json_mapping(self.data))
        for name in ("observed_at", "received_at"):
            timestamp = getattr(self, name)
            if timestamp is not None:
                object.__setattr__(self, name, _normalized_timestamp(timestamp))
        if self.sampled_at is not None:
            object.__setattr__(self, "sampled_at", _normalized_timestamp(self.sampled_at))

    def to_mapping(self) -> dict[str, object]:
        """Project the authoritative timestamps and freshness without recalculation."""
        return to_json_dict(self)
