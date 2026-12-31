"""Original report budget construction and finite delivery admission."""

from dataclasses import replace
from datetime import timedelta

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.time import format_iso, now, now_iso, parse_iso
from lagrange_os.runtime.contracts.execution import RegistrationReceipt
from lagrange_os.runtime.storage.contracts import (
    HandoffProgress,
    HandoffStatus,
    HandoffUpdate,
    OriginalRecord,
    TerminalReason,
)


def original_with_budget(
    original: OriginalRecord, *, started_at: str, timeout_s: float, attempt_limit: int
) -> OriginalRecord:
    """Bind the caller-fixed responsibility birth once, without changing report content."""
    if not original.receivers or original.started_at is not None:
        return original
    deadline = parse_iso(started_at, "handoff.started_at") + timedelta(seconds=timeout_s)
    return replace(
        original,
        started_at=started_at,
        deadline_at=format_iso(deadline),
        attempt_limit=attempt_limit,
    )


def delivery_remaining(progress: HandoffProgress | OriginalRecord, *, timeout_s: float) -> float:
    """Reject missing or expired original budgets instead of inventing a new deadline."""
    if (
        progress.started_at is None
        or progress.deadline_at is None
        or progress.attempt_limit is None
    ):
        raise TimeoutError("The original handoff has no trusted complete birth budget.")
    remaining = (parse_iso(progress.deadline_at, "handoff.deadline_at") - now()).total_seconds()
    if remaining <= 0:
        raise TimeoutError("The original handoff budget has expired.")
    return min(timeout_s, remaining)


def report_remaining(progress: HandoffProgress, *, timeout_s: float) -> float:
    """Keep Run deliveries pending across dependencies while bounding each I/O.

    Runtime startup and lifecycle use their original wall deadline. Run reports
    use the immutable interval as a per-call ceiling. Registration of a root is
    admitted separately by its original authority deadline.
    """
    if progress.reference.run_id is None:
        return delivery_remaining(progress, timeout_s=timeout_s)
    interval = parse_iso(progress.deadline_at, "handoff.deadline_at") - parse_iso(
        progress.started_at, "handoff.started_at"
    )
    return min(timeout_s, interval.total_seconds())


def exhausted(progress: HandoffProgress) -> bool:
    """Only Runtime handoffs have a finite lifetime attempt limit during delivery."""
    return progress.reference.run_id is None and progress.attempts >= progress.attempt_limit


def next_attempt(progress: HandoffProgress) -> int:
    """Persist the bounded backoff step without changing the original retry policy."""
    return min(progress.attempts + 1, progress.attempt_limit)


def handoff_update(
    progress: HandoffProgress,
    status: HandoffStatus,
    error: StructuredError | None = None,
    *,
    attempted: bool = True,
    terminal_reason: TerminalReason | None = None,
) -> HandoffUpdate:
    """Advance one receiver's progress without resetting its budget or first failure."""
    if status == "pending" and error is None:
        error = progress.error
    if error is not None:
        first = progress.error.details.get("first_failed_at") if progress.error else None
        if first is None and attempted and status == "pending":
            first = now_iso()
        if first is not None:
            error = replace(error, details={**error.details, "first_failed_at": first})
    return HandoffUpdate(
        progress.reference,
        progress.receiver_id,
        progress.revision,
        status,
        next_attempt(progress) if attempted else progress.attempts,
        deadline_at=progress.deadline_at,
        error=error,
        attempt_limit=progress.attempt_limit,
        started_at=progress.started_at,
        terminal_reason=terminal_reason,
        terminal_at=now_iso() if terminal_reason else None,
    )


def registration_update(progress: HandoffProgress, receipt: RegistrationReceipt) -> HandoffUpdate:
    """A final receipt settles the original registration without spending another attempt."""
    if receipt.status == "pending":
        raise ValueError("A pending registration cannot be settled.")
    return handoff_update(
        progress,
        receipt.status,
        receipt.error,
        attempted=False,
        terminal_reason="receiver_rejected" if receipt.status == "rejected" else None,
    )


def progress_changed(progress: HandoffProgress, update: HandoffUpdate) -> bool:
    """At maximum backoff repeated pending replies may leave the CAS revision unchanged."""
    return (
        progress.status != update.status
        or progress.attempts != update.attempts
        or progress.error != update.error
        or progress.terminal_reason != update.terminal_reason
    )
