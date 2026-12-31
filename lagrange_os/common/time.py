"""OS time boundary backed by common-sdk-core's cross-repository-time-v1.

The SDK owns wall-clock reading, timezone conversion and ISO validation. This
module retains field-scoped diagnostics, the existing lowercase UTC suffix and
OS-owned strictly increasing lifecycle timestamps.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import common_sdk_core.time as sdk_time

SHANGHAI = sdk_time.SHANGHAI


def now() -> datetime:
    """Read the shared SDK clock as a Shanghai-aware datetime."""
    return sdk_time.now()


def now_iso() -> str:
    """Render the shared clock through the OS's replaceable time boundary."""
    return format_iso(now())


def format_iso(moment: datetime) -> str:
    """Use the SDK's six-digit Shanghai rendering; reject naive datetimes."""
    return sdk_time.format_iso(moment)


def parse_iso(value: str, field_name: str) -> datetime:
    """Delegate strict ISO validation to the SDK, retaining field diagnostics.

    Preserve the OS's lowercase ``z`` input compatibility and TypeError for
    non-string inputs. All other validation and error reasons belong to the SDK;
    device-specific precision truncation is not enabled at this general boundary.
    """
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    sdk_value = value[:-1] + "Z" if value.endswith("z") else value
    try:
        return sdk_time.parse_iso(sdk_value)
    except ValueError as error:
        raise ValueError(f"{field_name}: {error}") from error


def normalize_iso(value: str, field_name: str) -> str:
    """Normalize through SDK parsing and formatting with field-scoped errors."""
    return format_iso(parse_iso(value, field_name))


def next_iso(previous: str | None = None, *, current: str | None = None) -> str:
    """Return a standard timestamp strictly after ``previous``.

    ``current`` optionally supplies an already sampled timestamp; it is validated
    and normalized with the same rules as external input. Omitting it reads the
    wall clock. This compatible override lets producers sample outside locks.

    OS-owned lifecycle update times increase strictly. The wall clock normally
    supplies that on its own; only when it has not advanced past ``previous``
    is the result pushed one microsecond ahead. A pushed value is a logical
    sequence position, not a physical observation instant, and must not be
    used as cross-device causal evidence.

    Hub report ordering uses original source revisions independently of these
    timestamps.
    """

    moment = now() if current is None else parse_iso(current, "next_iso.current")
    if previous is not None:
        previous_time = parse_iso(previous, "next_iso.previous")
        if moment <= previous_time:
            moment = previous_time + timedelta(microseconds=1)
    return format_iso(moment)
