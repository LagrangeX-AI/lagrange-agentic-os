"""Stable hashing helpers for JSON-safe contract payloads."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from functools import lru_cache
from json.encoder import encode_basestring_ascii
from typing import Any, cast

from lagrange_os.common.serialization import (
    UNSET,
    FrozenJsonMapping,
    _frozen_canonical_json,
    _frozen_sha256,
)

_TYPE_INT = int
_TYPE_STR = str
_TYPE_FLOAT = float
_TYPE_BOOL = bool


def stable_json_hash(value: Mapping[str, object]) -> str:
    """Return the deterministic canonical SHA-256 hex digest for a JSON-safe mapping."""
    if type(value) is FrozenJsonMapping:
        return _frozen_sha256(value)
    parts: list[str] = []
    _append_canonical_json(value, parts)
    return hashlib.sha256("".join(parts).encode("utf-8")).hexdigest()


@lru_cache(maxsize=256)
def _sorted_dataclass_fields(cls: Any) -> tuple[tuple[str, bool, bool], ...]:
    return tuple(
        (
            item_field.name,
            bool(item_field.metadata.get("omit_unset")),
            bool(item_field.metadata.get("omit_none")),
        )
        for item_field in sorted(fields(cls), key=lambda descriptor: descriptor.name)
    )


def _pair_key(pair: tuple[str, object]) -> str:
    return pair[0]


_IS_DATACLASS_CACHE: dict[type[object], bool] = {}


def _is_dataclass_type(cls: type[object]) -> bool:
    cached = _IS_DATACLASS_CACHE.get(cls)
    if cached is not None:
        return cached
    result = is_dataclass(cls)
    if len(_IS_DATACLASS_CACHE) < 1024:
        _IS_DATACLASS_CACHE[cls] = result
    return result


def _append_canonical_json(value: object, out: list[str]) -> None:
    if value is None:
        out.append("null")
        return
    value_type = type(value)
    if value_type is _TYPE_STR:
        out.append(encode_basestring_ascii(cast(str, value)))
        return
    if value_type is FrozenJsonMapping:
        out.append(_frozen_canonical_json(cast(FrozenJsonMapping, value)))
        return
    if value_type is _TYPE_BOOL:
        out.append("true" if value else "false")
        return
    if value_type is _TYPE_INT:
        out.append(str(value))
        return
    if value_type is _TYPE_FLOAT:
        out.append(json.dumps(value))
        return
    if value_type is tuple or value_type is list:
        _append_sequence_json(cast(tuple[object, ...] | list[object], value), out)
        return
    if value_type is dict:
        _append_mapping_json(cast(Mapping[object, object], value), out)
        return
    if _is_dataclass_type(value_type):
        _append_dataclass_json(value, out)
        return
    if isinstance(value, (str, int, float, bool)):
        out.append(json.dumps(value))
        return
    if isinstance(value, Mapping):
        _append_mapping_json(value, out)
        return
    if isinstance(value, (tuple, list)):
        _append_sequence_json(value, out)
        return
    raise TypeError("Contract value must be JSON-safe.")


def _append_dataclass_json(value: object, out: list[str]) -> None:
    out.append("{")
    first = True
    for name, omit_unset, omit_none in _sorted_dataclass_fields(cast(Any, type(value))):
        item = getattr(value, name)
        if item is UNSET and omit_unset:
            continue
        if item is None and omit_none:
            continue
        if not first:
            out.append(",")
        first = False
        out.append(encode_basestring_ascii(name))
        out.append(":")
        _append_canonical_json(item, out)
    out.append("}")


def _append_mapping_json(value: Mapping[object, object], out: list[str]) -> None:
    pairs: list[tuple[str, object]] = []
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError("Contract mapping keys must be strings and JSON-safe.")
        pairs.append((key, item))
    pairs.sort(key=_pair_key)
    out.append("{")
    first = True
    for key, item in pairs:
        if not first:
            out.append(",")
        first = False
        out.append(encode_basestring_ascii(key))
        out.append(":")
        _append_canonical_json(item, out)
    out.append("}")


def _append_sequence_json(value: tuple[object, ...] | list[object], out: list[str]) -> None:
    out.append("[")
    for index, item in enumerate(value):
        if index:
            out.append(",")
        _append_canonical_json(item, out)
    out.append("]")
