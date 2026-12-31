"""Invocation-local cancellation and deadline for an actual external planning turn."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import isfinite
from time import monotonic


@dataclass(frozen=True)
class PlannerCall:
    """Original dispatched invocation, shareable with its provider's interrupt worker."""

    call_id: str
    control_generation: int
    deadline: float
    _wait: Callable[[float], bool] = field(repr=False, compare=False)

    def wait_invalidated(self, timeout_s: float = 0) -> bool:
        """Wait up to timeout_s for this call's cutoff or monotonic deadline."""
        if not isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("Invalid planner wait duration.")
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            return True
        return self._wait(min(remaining, timeout_s)) or monotonic() >= self.deadline


_CURRENT: ContextVar[PlannerCall | None] = ContextVar("planner_call", default=None)


def current_planner_call() -> PlannerCall | None:
    """Return the original claimed invocation during AgentLoop.next."""
    return _CURRENT.get()


@contextmanager
def bind_planner_call(call: PlannerCall) -> Iterator[None]:
    """Expose only this claim for the duration of the original Runtime computation."""
    token = _CURRENT.set(call)
    try:
        yield
    finally:
        _CURRENT.reset(token)
