"""A persisted planning reservation intent; process timer clocks remain with Runtime."""

from dataclasses import dataclass

from lagrange_os.common.time import normalize_iso


@dataclass(frozen=True)
class WakeReservation:
    """Original proposal identity and absolute due time; never an execution permission."""

    token: str
    iteration_id: str
    due_at: str
    delivered: bool = False

    def __post_init__(self) -> None:
        if not self.token.strip() or not self.iteration_id.strip():
            raise ValueError("Wake reservation requires original token and iteration identity.")
        if type(self.delivered) is not bool:
            raise ValueError("Wake reservation delivered flag must be boolean.")
        object.__setattr__(self, "due_at", normalize_iso(self.due_at, "WakeReservation.due_at"))
