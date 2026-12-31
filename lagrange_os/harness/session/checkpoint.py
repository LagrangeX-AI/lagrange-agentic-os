"""Explicit export of one committed Run version."""

from __future__ import annotations

from dataclasses import dataclass, field

from lagrange_os.common.time import normalize_iso, now_iso
from lagrange_os.harness.session.run import RunResult
from lagrange_os.harness.session.run_state import RunState


@dataclass(frozen=True)
class Checkpoint:
    """Detached facts for inspection or transfer, without execution authority.

    ``source_revision`` identifies the exported committed version. The export is
    never written back as a second state owner or used to authorize execution.
    """

    source_revision: int
    run_state: RunState
    result: RunResult | None = None
    created_at: str = field(default_factory=now_iso)

    def __post_init__(self) -> None:
        if type(self.source_revision) is not int or self.source_revision < 0:
            raise ValueError("Checkpoint.source_revision must be nonnegative.")
        if self.result is not None and self.result.run_id != self.run_state.run_id:
            raise ValueError("Checkpoint result belongs to another Run.")
        object.__setattr__(
            self, "created_at", normalize_iso(self.created_at, "Checkpoint.created_at")
        )
