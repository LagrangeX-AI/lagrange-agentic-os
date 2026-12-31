"""Harness-owned controls projected from RuntimeProfile at run start."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite


@dataclass(frozen=True)
class RunDecisionControls:
    """Runtime-varying decision group controls used without RuntimeProfile."""

    concurrency_enabled: bool = False
    max_decisions_per_step: int = 1
    max_parallel_dispatches: int = 1
    allowed_kinds: tuple[str, ...] = ("tool_call", "device_action")

    def __post_init__(self) -> None:
        if self.max_decisions_per_step <= 0:
            raise ValueError("RunDecisionControls.max_decisions_per_step must be positive.")
        if self.max_parallel_dispatches <= 0:
            raise ValueError("RunDecisionControls.max_parallel_dispatches must be positive.")
        _validate_string_tuple(self.allowed_kinds, "allowed_kinds")


@dataclass(frozen=True)
class RunControls:
    """Typed run controls consumed by Harness and Runtime resume paths."""

    require_real_device_approval: bool = True
    decision: RunDecisionControls = field(default_factory=RunDecisionControls)
    recovery_timeout_s: float = 60.0
    cleanup_grace_timeout_s: float = 5.0
    max_duration_s: float = 300.0
    call_timeout_s: float = 30.0
    planner_call_timeout_s: float | None = field(
        default=None, kw_only=True, metadata={"omit_none": True}
    )
    max_control_calls: int = 64
    max_wake_after_s: float = 300.0
    max_iterations: int = 32
    max_inflight_operations_per_run: int = 32
    reserved_query_slots: int = 0
    recent_history_limit: int = 32

    def operation_limit(self, *, short_query: bool) -> int:
        """Withhold trusted short-query capacity from long-lived Actions."""
        return self.max_inflight_operations_per_run - (
            0 if short_query else self.reserved_query_slots
        )

    def __post_init__(self) -> None:
        planner = self.planner_call_timeout_s
        if planner is not None and (type(planner) not in {int, float} or not 0 < planner <= 600):
            raise ValueError("RunControls.planner_call_timeout_s must be in (0, 600].")
        for name in (
            "recovery_timeout_s",
            "cleanup_grace_timeout_s",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError(f"RunControls.{name} must be finite and positive.")
        if (
            type(self.max_inflight_operations_per_run) is not int
            or self.max_inflight_operations_per_run <= 0
        ):
            raise ValueError(
                "RunControls.max_inflight_operations_per_run must be a positive integer."
            )
        if type(self.reserved_query_slots) is not int or not (
            0 <= self.reserved_query_slots < self.max_inflight_operations_per_run
        ):
            raise ValueError("reserved_query_slots must leave at least one ordinary slot.")
        for name, ceiling in (
            ("max_duration_s", 86400),
            ("call_timeout_s", 300),
            ("max_wake_after_s", 3600),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or not 0 < value <= ceiling:
                raise ValueError(f"RunControls.{name} must be finite, positive and <= {ceiling}.")
        if type(self.max_control_calls) is not int or not 0 < self.max_control_calls <= 10000:
            raise ValueError("RunControls.max_control_calls must be an integer in [1, 10000].")
        if type(self.recent_history_limit) is not int or self.recent_history_limit <= 0:
            raise ValueError("RunControls.recent_history_limit must be a positive integer.")
        if self.max_iterations <= 0:
            raise ValueError("RunControls.max_iterations must be positive.")


def _validate_string_tuple(value: tuple[str, ...], field_name: str) -> None:
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"RunDecisionControls.{field_name} must be non-empty strings.")
