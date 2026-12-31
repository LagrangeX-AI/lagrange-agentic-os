"""Computation evidence budgets shared by admission and execution report mapping."""

import math
from collections.abc import Mapping

from lagrange_os.common._json import dumps_utf8_bytes, is_exp_float
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import (
    FrozenJsonMapping,
    _frozen_evidence_valid,
    _frozen_utf8_size,
)

MAX_EVIDENCE_DEPTH = 24

MAX_ACTUAL_INPUT_BYTES = 256 * 1024
MAX_CANDIDATE_OUTPUT_BYTES = 64 * 1024
MAX_EXECUTION_REQUEST_BYTES = 64 * 1024
MAX_EVALUATION_OUTPUT_BYTES = 64 * 1024
MAX_EXECUTION_OUTPUT_BYTES = 64 * 1024
MAX_TERMINAL_WORLD_BYTES = 128 * 1024
MAX_EXECUTION_RECORD_BYTES = 512 * 1024
MAX_TERMINAL_REPORT_BYTES = 768 * 1024


def evidence_size(value: object) -> int:
    """Count the complete UTF-8 JSON value, including structural overhead."""
    if type(value) is FrozenJsonMapping and _frozen_evidence_valid(value):
        return _frozen_utf8_size(value)
    exp_float = [False]
    _validate_evidence_json(value, 0, exp_float)
    return len(dumps_utf8_bytes(value, has_exp_float=exp_float[0]))


class EvidenceLimitError(ValueError):
    """An external value exceeds the boundary; only its size and digest are retained."""

    def __init__(self, value: Mapping[str, object], limit: int) -> None:
        self.size_bytes = evidence_size(value)
        self.digest = stable_json_hash(value)
        self.limit_bytes = limit
        super().__init__("Computation evidence exceeds its retained size budget.")

    def details(self) -> dict[str, object]:
        """Return bounded neutral facts without duplicating oversized provider data."""
        return {
            "size_bytes": self.size_bytes,
            "digest": self.digest,
            "limit_bytes": self.limit_bytes,
        }


def _validate_scalar_evidence(value: object, exp_float: list[bool] | None) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, str):
        if "\x00" in value:
            raise ValueError("Evidence strings cannot contain NUL.")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Evidence numbers must be finite.")
        if exp_float is not None and is_exp_float(value):
            exp_float[0] = True
        return
    raise ValueError("Evidence must contain only JSON values.")


def _validate_evidence_json(
    value: object, depth: int = 0, exp_float: list[bool] | None = None
) -> None:
    """Reserve eight levels for typed report and persisted fact envelopes (Hub limit 32)."""
    if depth > MAX_EVIDENCE_DEPTH:
        raise ValueError("Computation evidence nesting exceeds its report budget.")
    if isinstance(value, dict):
        next_depth = depth + 1
        for key, item in value.items():
            if not isinstance(key, str) or "\x00" in key:
                raise ValueError("Evidence keys must be strings without NUL.")
            _validate_evidence_json(item, next_depth, exp_float)
        return
    if isinstance(value, (list, tuple)):
        next_depth = depth + 1
        for item in value:
            _validate_evidence_json(item, next_depth, exp_float)
        return
    _validate_scalar_evidence(value, exp_float)
