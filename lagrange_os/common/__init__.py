"""OS-wide common helpers shared by runtime, harness, and device API."""

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.ids import new_global_id
from lagrange_os.common.logging import (
    JsonLogFormatter,
    get_structured_logger,
    level_for_event,
    structured_log_extra,
)
from lagrange_os.common.payloads import (
    error_payload,
    mapping_payload,
    runtime_error,
    structured_error_from_object,
)
from lagrange_os.common.serialization import (
    JsonPrimitive,
    assert_json_safe,
    from_json_dict,
    to_json_dict,
    to_json_value,
)
from lagrange_os.common.time import (
    format_iso,
    next_iso,
    normalize_iso,
    now,
    now_iso,
    parse_iso,
)

__all__ = [
    "JsonPrimitive",
    "JsonLogFormatter",
    "StructuredError",
    "assert_json_safe",
    "error_payload",
    "format_iso",
    "from_json_dict",
    "get_structured_logger",
    "level_for_event",
    "mapping_payload",
    "new_global_id",
    "next_iso",
    "normalize_iso",
    "now",
    "now_iso",
    "parse_iso",
    "runtime_error",
    "stable_json_hash",
    "structured_error_from_object",
    "structured_log_extra",
    "to_json_dict",
    "to_json_value",
]
