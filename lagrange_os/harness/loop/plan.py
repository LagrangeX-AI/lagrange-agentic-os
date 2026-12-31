"""Optional Agent-authored Run display, independent of execution identity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

RunPlanStepStatus = Literal["pending", "in_progress", "succeeded", "failed"]
_RUN_PLAN_STEP_STATUSES = {"pending", "in_progress", "succeeded", "failed"}


@dataclass(frozen=True)
class RunPlanStep:
    """One display step; its status supplies no execution evidence."""

    __strict_json_fields__: ClassVar[bool] = True
    description: str
    status: RunPlanStepStatus = "pending"

    def __post_init__(self) -> None:
        _require_non_empty(self.description, "RunPlanStep.description")
        if self.status not in _RUN_PLAN_STEP_STATUSES:
            raise ValueError("RunPlanStep.status is invalid.")


@dataclass(frozen=True)
class RunPlan:
    """Complete optional display value, replaced or cleared by admitted proposals."""

    __strict_json_fields__: ClassVar[bool] = True
    steps: tuple[RunPlanStep, ...]
    summary: str | None = None

    def __post_init__(self) -> None:
        if self.summary is not None:
            _require_non_empty(self.summary, "RunPlan.summary")
        if not isinstance(self.steps, tuple) or not all(
            isinstance(step, RunPlanStep) for step in self.steps
        ):
            raise TypeError("RunPlan.steps must contain RunPlanStep values.")


def _require_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")
