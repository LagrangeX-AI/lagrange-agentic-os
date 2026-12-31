"""Run budget calculations shared by timeouts, dispatch, and planning."""

from datetime import datetime, timedelta
from typing import Protocol

from lagrange_os.common.time import format_iso, parse_iso


class ExecutionBudgetFacts(Protocol):
    @property
    def execution_deadline_at(self) -> str | None: ...

    @property
    def base_soft_deadline_at(self) -> str | None: ...

    @property
    def hard_delegate_deadline_at(self) -> str | None: ...

    @property
    def root_paused_offset_at_start(self) -> float: ...


def earliest_deadline(first: str | None, second: str | None) -> str | None:
    """Compare absolute deadlines and preserve the original normalized value."""
    if first is None:
        return second
    if second is None:
        return first
    return min(first, second, key=lambda value: parse_iso(value, "execution deadline"))


def effective_soft_deadline(facts: ExecutionBudgetFacts, root_paused_total: float) -> str | None:
    """Apply only credit accrued after this Run took its base budget."""
    base = facts.base_soft_deadline_at
    if base is None:
        return facts.execution_deadline_at  # A deadline from the prior persisted format.
    original = earliest_deadline(base, facts.hard_delegate_deadline_at)
    tightened = facts.execution_deadline_at
    if tightened is not None and earliest_deadline(original, tightened) != original:
        base = tightened
    added = max(0.0, root_paused_total - facts.root_paused_offset_at_start)
    if not added:
        return base
    return format_iso(parse_iso(base, "base_soft_deadline_at") + timedelta(seconds=added))


def effective_execution_deadline(
    facts: ExecutionBudgetFacts, root_paused_total: float
) -> str | None:
    """Apply the independent, unextended delegate limit to the effective soft budget."""
    return earliest_deadline(
        effective_soft_deadline(facts, root_paused_total), facts.hard_delegate_deadline_at
    )


def remaining_duration(deadline_at: str | None, *, sampled: datetime) -> float | None:
    """Compute one remaining wall-clock duration for Context and dispatch receipts."""
    if deadline_at is None:
        return None
    return max(0.0, (parse_iso(deadline_at, "execution deadline") - sampled).total_seconds())
