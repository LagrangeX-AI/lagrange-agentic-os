"""World-state service boundary errors."""

from __future__ import annotations

from lagrange_os.common.errors import StructuredError


class WorldStateServiceError(RuntimeError):
    """Carry one world-state service failure as a stable StructuredError."""

    def __init__(self, error: StructuredError) -> None:
        super().__init__(error.message)
        self.error = error
