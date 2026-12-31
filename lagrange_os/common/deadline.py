"""Finite process-local I/O deadlines, separate from persisted responsibility budgets."""

from math import isfinite
from time import monotonic


class Deadline:
    """Spend one positive finite duration across successive synchronous calls."""

    def __init__(self, timeout_s: float) -> None:
        if type(timeout_s) not in {int, float} or not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("I/O timeout must be positive and finite.")
        self._expires = monotonic() + timeout_s

    def remaining(self) -> float:
        """Return a positive remaining duration or prohibit a new I/O call."""
        remaining = self._expires - monotonic()
        if remaining <= 0:
            raise TimeoutError("The original I/O deadline has expired.")
        return remaining

    def tighten(self, timeout_s: float) -> None:
        """Apply a narrower responsibility limit without extending this operation."""
        self._expires = min(self._expires, Deadline(timeout_s)._expires)
