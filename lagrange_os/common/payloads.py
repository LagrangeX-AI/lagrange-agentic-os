"""Small JSON-safe payload helpers shared by OS runtime services."""

from __future__ import annotations

from typing import Mapping

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.time import now_iso


def mapping_payload(value: object) -> dict[str, object]:
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def error_payload(error: StructuredError | None) -> dict[str, object]:
    if error is None:
        return {}
    return {
        "code": error.code,
        "message": error.message,
        "details": dict(error.details),
        "retryable": error.retryable,
        "recovery_hint": error.recovery_hint,
    }


def structured_error_from_object(
    value: object,
    *,
    fallback_code: str = "runtime.error",
    fallback_message: str = "Runtime error.",
) -> StructuredError:
    if isinstance(value, StructuredError):
        return value
    if isinstance(value, Mapping):
        return StructuredError(
            code=str(value.get("code", fallback_code)),
            message=str(value.get("message", fallback_message)),
            retryable=bool(value.get("retryable", False)),
            recovery_hint=(
                str(value["recovery_hint"]) if value.get("recovery_hint") is not None else None
            ),
            source=str(value["source"]) if value.get("source") is not None else None,
            details=mapping_payload(value.get("details", {})),
        )
    return StructuredError(code=fallback_code, message=fallback_message)


def runtime_error(code: str, message: str) -> StructuredError:
    return StructuredError(code=code, message=message, source="harness.kernel")


def now() -> str:
    """Return the current timestamp in the shared contract format."""
    return now_iso()
