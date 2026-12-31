"""Structured error contract shared across OS layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from lagrange_os.common.serialization import assert_json_safe


class RuntimeContractError(ValueError):
    """Runtime error with a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class StructuredError:
    """Serializable error safe for events, checkpoints, and results."""

    code: str
    message: str
    retryable: bool = False
    recovery_hint: str | None = None
    source: str | None = None
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.code.strip():
            raise ValueError("StructuredError.code must be non-empty.")
        if not self.message.strip():
            raise ValueError("StructuredError.message must be non-empty.")
        assert_json_safe(self.details)


class DeviceOperationObservationError(Exception):
    """Report a local inability to submit, observe, or receive an operation result.

    ``diagnostic`` must be safe to expose. This exception supplies no execution
    status, physical effect, or stop proof. Runtime owns any local settlement;
    direct DeviceExecutor callers must handle this breaking failure channel.
    """

    def __init__(self, diagnostic: StructuredError) -> None:
        self.diagnostic = diagnostic
        super().__init__(diagnostic.message)
