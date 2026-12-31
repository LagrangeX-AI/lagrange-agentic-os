"""Bounded waiting and neutral failure text for the device stage of creation.

Both are decisions the pool applies but does not own: how long one Runtime waits
for its devices, and what an attributable device failure is allowed to say. The
second exists because provider exception text can carry credentials, connection
strings or private configuration, and this text reaches the status service and
the close report.
"""

from __future__ import annotations

from dataclasses import dataclass

from lagrange_os.common.errors import StructuredError
from lagrange_os.runtime.contracts.errors import RuntimeContractError

DEFAULT_DEVICE_TIMEOUT_S = 30.0
DEFAULT_STAGE_TIMEOUT_S = 120.0

# Stable, non-leaking text for every attributable device failure.
_FAILURE_MESSAGES = {
    "device.initialization.construction_failed": "Device construction failed.",
    "device.initialization.stage_unavailable": (
        "The device stage could not start; no device was offered to its provider."
    ),
    "device.initialization.failed": "Device provider initialization failed.",
    "device.initialization.invalid_result": (
        "initialize_device must return None and report connectivity via deps."
    ),
}


@dataclass(frozen=True)
class DeviceStageBudget:
    """Bounded waiting for the device stage of creation.

    Expiry ends waiting, not the provider: in-flight resources stay pending and
    owned by this Runtime until they actually settle.
    """

    per_device_s: float = DEFAULT_DEVICE_TIMEOUT_S
    stage_s: float = DEFAULT_STAGE_TIMEOUT_S

    def __post_init__(self) -> None:
        if self.per_device_s <= 0 or self.stage_s <= 0:
            raise RuntimeContractError(
                "runtime.device.invalid_config",
                "DeviceStageBudget values must be positive.",
            )


def initialization_failure(device_id: str, code: str, exc: Exception) -> StructuredError:
    """Classify one attributable initialization failure without provider text.

    Only a stable code, the device identity and the exception type leave this
    boundary; the original exception stays local.
    """

    return StructuredError(
        code=code,
        message=_FAILURE_MESSAGES[code],
        source="runtime",
        details={"device_id": device_id, "exception_type": type(exc).__name__},
    )


def initialization_timeout(device_id: str) -> StructuredError:
    """Describe an attempt whose thread outlived its budget and still runs."""

    return StructuredError(
        code="device.initialization.timeout",
        message="Device initialization exceeded its budget and is still in flight.",
        source="runtime",
        details={"device_id": device_id},
        retryable=False,
    )
