"""Fast JSON encoding helpers powered by ``orjson`` with exact stdlib parity."""

from __future__ import annotations

import json
import math
from typing import Any

import orjson


def is_exp_float(value: float) -> bool:
    """Return True if float formatting could differ between orjson and stdlib json."""
    if value == 0.0:
        return False
    magnitude = abs(value)
    return magnitude < 1e-4 or magnitude >= 1e16


def canonical_json_and_utf8_size(encoded: Any, *, has_exp_float: bool = False) -> tuple[str, int]:
    """Return ``(canonical_ascii_json, utf8_byte_size)`` with exact stdlib parity.

    Uses ``orjson`` for the common case (finite ASCII values without extreme
    scientific floats) and falls back to stdlib ``json`` only when needed to
    preserve bit-identical canonical SHA-256 digests.
    """
    if not has_exp_float:
        try:
            raw = orjson.dumps(encoded, option=orjson.OPT_SORT_KEYS)
        except TypeError:
            pass
        else:
            utf8_size = len(raw)
            if raw.isascii() and b"\x7f" not in raw:
                return raw.decode("ascii"), utf8_size
            canonical = json.dumps(encoded, allow_nan=False, sort_keys=True, separators=(",", ":"))
            return canonical, utf8_size
    canonical = json.dumps(encoded, allow_nan=False, sort_keys=True, separators=(",", ":"))
    if canonical.isascii():
        return canonical, len(canonical)
    utf8_size = len(
        json.dumps(encoded, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    return canonical, utf8_size


def dumps_utf8_bytes(value: Any, *, has_exp_float: bool = False) -> bytes:
    """Serialize a validated JSON value to compact UTF-8 bytes."""
    if not has_exp_float:
        try:
            return orjson.dumps(value)
        except TypeError:
            pass
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
        "utf-8"
    )


def dumps_compact_str(value: Any) -> str:
    """Serialize a JSON-compatible object to a compact UTF-8 string (e.g. logs)."""
    try:
        return orjson.dumps(value).decode("utf-8")
    except TypeError:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def check_finite_float(value: float) -> float:
    """Validate float finiteness before handing off to ``orjson``."""
    if not math.isfinite(value):
        raise ValueError("Out of range float values are not JSON compliant.")
    return float.__float__(value)


def loads_json(raw: str | bytes) -> Any:
    """Parse JSON while preserving arbitrary-precision integers past 64 bits."""
    return json.loads(raw)


def loads_json_fast(raw: str | bytes) -> Any:
    """Parse JSON with ``orjson`` when caller already proved all integers fit 64 bits."""
    return orjson.loads(raw)
