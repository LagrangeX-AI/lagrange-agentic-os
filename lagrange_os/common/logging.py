"""Structured JSON logging helpers shared across OS layers."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import TextIO

from lagrange_os.common._json import dumps_compact_str
from lagrange_os.common.time import now_iso

_STRUCTURED_FIELDS_ATTR = "_lagrange_log_fields"
_STRUCTURED_MESSAGE_ATTR = "_lagrange_log_message"


class JsonLogFormatter(logging.Formatter):
    """Format each log record as one compact JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a log record's structured fields and exception as JSON."""
        entry: dict[str, object] = {
            "timestamp": now_iso(),
            "level": record.levelname,
        }
        fields_value = getattr(record, _STRUCTURED_FIELDS_ATTR, None)
        if isinstance(fields_value, Mapping):
            for key, value in fields_value.items():
                if value is not None:
                    entry[str(key)] = _normalize_log_value(value)
        structured_message = getattr(record, _STRUCTURED_MESSAGE_ATTR, None)
        if structured_message is not None:
            entry["message"] = str(structured_message)
        else:
            message = record.getMessage()
            if message:
                entry["message"] = message
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return dumps_compact_str(entry)


def structured_log_extra(
    *,
    message: str | None = None,
    fields: Mapping[str, object] | None = None,
    **field_values: object,
) -> dict[str, object]:
    """Build a ``logging`` extra dict for structured JSON log output."""

    clean_fields: dict[str, object] = {}
    for source in (fields or {}, field_values):
        for key, value in source.items():
            if value is not None:
                clean_fields[str(key)] = _normalize_log_value(value)
    extra: dict[str, object] = {}
    if clean_fields:
        extra[_STRUCTURED_FIELDS_ATTR] = clean_fields
    if message is not None:
        extra[_STRUCTURED_MESSAGE_ATTR] = message
    return extra


def get_structured_logger(
    name: str,
    *,
    stream: TextIO | None = None,
    level: int = logging.DEBUG,
) -> logging.Logger:
    """Return a logger with one JSON formatter-backed stream handler."""

    logger = logging.getLogger(name)
    if not any(
        isinstance(getattr(handler, "formatter", None), JsonLogFormatter)
        for handler in logger.handlers
    ):
        handler = logging.StreamHandler(stream)
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def level_for_event(
    event_name: str,
    *,
    debug_events: Iterable[str] = (),
    warning_events: Iterable[str] = (),
    error_events: Iterable[str] = (),
    error_suffixes: Iterable[str] = ("_failed",),
    default: int = logging.INFO,
) -> int:
    """Return a logging level for an event name using caller-owned policy."""

    if event_name in set(debug_events):
        return logging.DEBUG
    if event_name in set(warning_events):
        return logging.WARNING
    if event_name in set(error_events):
        return logging.ERROR
    if any(event_name.endswith(suffix) for suffix in error_suffixes):
        return logging.ERROR
    return default


def _normalize_log_value(value: object) -> object:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Enum):
        return _normalize_log_value(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _normalize_log_value(getattr(value, field.name)) for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _normalize_log_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_normalize_log_value(item) for item in value]
    return str(value)


__all__ = [
    "JsonLogFormatter",
    "get_structured_logger",
    "level_for_event",
    "structured_log_extra",
]
