"""JSON-safe serialization helpers shared by OS boundary contracts."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import lru_cache
from types import MappingProxyType, NoneType, UnionType
from typing import Any, Literal, TypeVar, Union, cast, get_args, get_origin, get_type_hints

from lagrange_os.common._json import (
    canonical_json_and_utf8_size,
    is_exp_float,
    loads_json,
    loads_json_fast,
)

T = TypeVar("T")

JsonPrimitive = str | int | float | bool | None
_MAX_EVIDENCE_DEPTH = 24
_TYPE_STR = str
_TYPE_INT = int
_TYPE_FLOAT = float
_TYPE_BOOL = bool


class Unset(Enum):
    """Absence marker for explicitly optional JSON fields; never a JSON value."""

    TOKEN = "unset"


UNSET = Unset.TOKEN


@lru_cache(maxsize=256)
def _dataclass_fields(cls: Any) -> tuple[tuple[str, bool, bool], ...]:
    return tuple(
        (
            item.name,
            bool(item.metadata.get("omit_unset")),
            bool(item.metadata.get("omit_none")),
        )
        for item in fields(cls)
    )


@lru_cache(maxsize=256)
def _hydrate_meta(
    cls: Any,
) -> tuple[bool, frozenset[str], tuple[tuple[str, bool, object], ...]]:
    strict = bool(getattr(cls, "__strict_json_fields__", False))
    type_hints = get_type_hints(cls)
    init_fields = tuple(f for f in fields(cls) if f.init)
    allowed = frozenset(f.name for f in init_fields)
    specs = tuple(
        (f.name, bool(f.metadata.get("required_json")), type_hints.get(f.name, f.type))
        for f in init_fields
    )
    return strict, allowed, specs


def to_json_dict(obj: object) -> dict[str, object]:
    """Convert a dataclass contract to a JSON-safe dictionary."""
    if not is_dataclass(obj) or isinstance(obj, type):
        raise TypeError("to_json_dict() expects a dataclass contract instance.")
    encoded = to_json_value(obj)
    if not isinstance(encoded, dict):
        raise TypeError("to_json_dict() expected dataclass encoding to be a mapping.")
    return encoded


def from_json_dict(data: Mapping[str, object], target_type: type[T]) -> T:
    """Hydrate a dataclass contract from a JSON dictionary."""
    if not is_dataclass(target_type):
        raise TypeError("from_json_dict() expects a dataclass contract type.")
    return _from_json_value(data, target_type)


def assert_json_safe(value: object) -> None:
    """Raise if value cannot be safely persisted as JSON contract data."""
    if type(value) is FrozenJsonMapping:
        return
    _require_json_safe(value)


_JSON_SAFE_LEAVES = frozenset({_TYPE_STR, _TYPE_INT, _TYPE_FLOAT, _TYPE_BOOL})


def _require_json_safe(value: object) -> None:
    """Validate JSON persistence support without building a detached copy."""
    if value is None or type(value) in _JSON_SAFE_LEAVES:
        return
    vtype = type(value)
    if vtype is FrozenJsonMapping:
        return
    if _is_dataclass_type(vtype):
        for name, omit_unset, omit_none in _dataclass_fields(cast(Any, vtype)):
            item = getattr(value, name)
            if item is UNSET and omit_unset:
                continue
            if item is None and omit_none:
                continue
            _require_json_safe(item)
        return
    if isinstance(value, Mapping):
        _require_json_mapping(value)
        return
    if isinstance(value, (tuple, list)):
        _require_json_items(cast("Sequence[object]", value))
        return
    if isinstance(value, (str, int, float, bool)):
        return
    raise TypeError("Contract value must be JSON-safe.")


def _require_json_mapping(value: Mapping) -> None:
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError("Contract mapping keys must be strings and JSON-safe.")
        _require_json_safe(item)


def _require_json_items(value: Sequence[object]) -> None:
    for item in value:
        _require_json_safe(item)


def _normalize_scalar(value: object, flags: list[Any]) -> tuple[object, object] | None:
    if value is None:
        return None, None
    vtype = type(value)
    if vtype is _TYPE_STR:
        text = cast(str, value)
        if "\x00" in text:
            flags[1] = True
        return text, text
    if vtype is _TYPE_BOOL:
        return value, value
    if vtype is _TYPE_INT:
        ival = cast(int, value)
        if ival < -9223372036854775808 or ival > 18446744073709551615:
            flags[3] = True
        return value, value
    if vtype is _TYPE_FLOAT:
        _check_float(cast(float, value), flags)
        return value, value
    return _normalize_scalar_subclass(value, flags)


def _check_float(value: float, flags: list[Any]) -> None:
    if not math.isfinite(value):
        raise ValueError("Out of range float values are not JSON compliant.")
    if is_exp_float(value):
        flags[0] = True


def _normalize_scalar_subclass(value: object, flags: list[Any]) -> tuple[object, object] | None:
    if isinstance(value, str):
        clean = str.__str__(value)
        if "\x00" in clean:
            flags[1] = True
        return clean, clean
    if isinstance(value, bool):
        clean_bool = bool(value)
        return clean_bool, clean_bool
    if isinstance(value, int):
        clean_int = int.__int__(value)
        if clean_int < -9223372036854775808 or clean_int > 18446744073709551615:
            flags[3] = True
        return clean_int, clean_int
    if isinstance(value, float):
        clean_float = float.__float__(value)
        _check_float(clean_float, flags)
        return clean_float, clean_float
    return None


def _normalize_and_freeze(value: object, flags: list[Any], depth: int) -> tuple[object, object]:
    """Simultaneously build plain JSON dict/list and immutable MappingProxy/tuple tree."""
    if depth > flags[2]:
        flags[2] = depth
    if depth > _MAX_EVIDENCE_DEPTH:
        flags[1] = True
    scalar = _normalize_scalar(value, flags)
    if scalar is not None:
        return scalar
    vtype = type(value)
    if vtype is FrozenJsonMapping:
        frozen = cast(FrozenJsonMapping, value)
        child_depth = depth + frozen._max_depth
        if child_depth > flags[2]:
            flags[2] = child_depth
        if not frozen._evidence_valid or child_depth > _MAX_EVIDENCE_DEPTH:
            flags[1] = True
        if frozen._has_big_int:
            flags[3] = True
        return to_json_value(frozen), frozen._values
    if vtype is dict:
        return _normalize_and_freeze_mapping(cast("Mapping[Any, object]", value), flags, depth)
    if vtype is list or vtype is tuple:
        enc_list: list[object] = []
        frz_list: list[object] = []
        next_depth = depth + 1
        for item in cast("Sequence[object]", value):
            enc, frz = _normalize_and_freeze(item, flags, next_depth)
            enc_list.append(enc)
            frz_list.append(frz)
        return enc_list, tuple(frz_list)
    if _is_dataclass_type(vtype):
        return _normalize_and_freeze_dataclass(value, flags, depth)
    if isinstance(value, Mapping):
        return _normalize_and_freeze_mapping(value, flags, depth)
    if isinstance(value, (tuple, list)):
        enc_list = []
        frz_list = []
        next_depth = depth + 1
        for item in value:
            enc, frz = _normalize_and_freeze(item, flags, next_depth)
            enc_list.append(enc)
            frz_list.append(frz)
        return enc_list, tuple(frz_list)
    raise TypeError("Contract value must be JSON-safe.")


_IS_DATACLASS_CACHE: dict[type[object], bool] = {}


def _is_dataclass_type(cls: type[object]) -> bool:
    cached = _IS_DATACLASS_CACHE.get(cls)
    if cached is not None:
        return cached
    result = is_dataclass(cls)
    if len(_IS_DATACLASS_CACHE) < 1024:
        _IS_DATACLASS_CACHE[cls] = result
    return result


def _normalize_and_freeze_dataclass(
    value: object, flags: list[Any], depth: int
) -> tuple[dict[str, object], Mapping[str, object]]:
    enc_map: dict[str, object] = {}
    frz_map: dict[str, object] = {}
    next_depth = depth + 1
    for name, omit_unset, omit_none in _dataclass_fields(cast(Any, type(value))):
        item = getattr(value, name)
        if item is UNSET and omit_unset:
            continue
        if item is None and omit_none:
            continue
        enc, frz = _normalize_and_freeze(item, flags, next_depth)
        enc_map[name] = enc
        frz_map[name] = frz
    return enc_map, MappingProxyType(frz_map)


def _normalize_and_freeze_mapping(
    value: Mapping[Any, object], flags: list[Any], depth: int
) -> tuple[dict[str, object], Mapping[str, object]]:
    enc_map: dict[str, object] = {}
    frz_map: dict[str, object] = {}
    next_depth = depth + 1
    for key, item in value.items():
        if type(key) is _TYPE_STR:
            clean_key = key
        elif isinstance(key, str):
            clean_key = str.__str__(key)
        else:
            raise TypeError("Contract mapping keys must be strings and JSON-safe.")
        if "\x00" in clean_key:
            flags[1] = True
        enc, frz = _normalize_and_freeze(item, flags, next_depth)
        enc_map[clean_key] = enc
        frz_map[clean_key] = frz
    return enc_map, MappingProxyType(frz_map)


class FrozenJsonMapping(Mapping[str, object]):
    """Detached JSON object with recursively immutable contents and copy semantics.

    Only construction validates/freezes producer data. Reusing this value in a
    replaced contract preserves the same immutable evidence without walking it.
    External mapping proxies still require detachment: their backing data may mutate.
    """

    __slots__ = (
        "_canonical_json",
        "_utf8_size",
        "_sha256",
        "_evidence_valid",
        "_max_depth",
        "_has_big_int",
        "_values",
    )
    _values: Mapping[str, object]
    _canonical_json: str
    _utf8_size: int
    _sha256: str | None
    _evidence_valid: bool
    _max_depth: int
    _has_big_int: bool

    def __init__(self, value: Mapping[str, object]) -> None:
        if hasattr(self, "_values"):
            raise TypeError("Frozen JSON values cannot be reinitialized.")
        if not isinstance(value, Mapping):
            raise TypeError("Expected a JSON object.")
        # flags = [has_exp_float, evidence_invalid, max_depth, has_big_int]
        flags: list[Any] = [False, False, 0, False]
        encoded, frozen_values = _normalize_and_freeze_mapping(value, flags, 0)
        canonical, utf8_size = canonical_json_and_utf8_size(encoded, has_exp_float=flags[0])
        object.__setattr__(self, "_canonical_json", canonical)
        object.__setattr__(self, "_utf8_size", utf8_size)
        object.__setattr__(self, "_sha256", None)
        object.__setattr__(self, "_evidence_valid", not flags[1])
        object.__setattr__(self, "_max_depth", flags[2])
        object.__setattr__(self, "_has_big_int", flags[3])
        object.__setattr__(self, "_values", frozen_values)

    @classmethod
    def _from_precomputed(
        cls,
        *,
        canonical: str,
        utf8_size: int,
        evidence_valid: bool,
        max_depth: int,
        values: Mapping[str, object],
        has_big_int: bool = False,
    ) -> FrozenJsonMapping:
        instance = object.__new__(cls)
        object.__setattr__(instance, "_canonical_json", canonical)
        object.__setattr__(instance, "_utf8_size", utf8_size)
        object.__setattr__(instance, "_sha256", None)
        object.__setattr__(instance, "_evidence_valid", evidence_valid)
        object.__setattr__(instance, "_max_depth", max_depth)
        object.__setattr__(instance, "_has_big_int", has_big_int)
        object.__setattr__(instance, "_values", values)
        return instance

    def __init_subclass__(cls) -> None:
        raise TypeError("Frozen JSON values cannot carry mutable subclass state.")

    def __setattr__(self, name: str, value: object) -> None:
        raise TypeError("Frozen JSON values are immutable.")

    def __delattr__(self, name: str) -> None:
        raise TypeError("Frozen JSON values are immutable.")

    def __getitem__(self, key: str) -> object:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __deepcopy__(self, memo: dict[int, object]) -> FrozenJsonMapping:
        return self


def freeze_json_mapping(value: Mapping[str, object]) -> Mapping[str, object]:
    """Detach and freeze producer JSON; preserve already frozen evidence exactly."""
    return value if type(value) is FrozenJsonMapping else FrozenJsonMapping(value)


def _frozen_canonical_json(mapping: FrozenJsonMapping) -> str:
    return mapping._canonical_json


def _frozen_utf8_size(mapping: FrozenJsonMapping) -> int:
    return mapping._utf8_size


def _frozen_evidence_valid(mapping: FrozenJsonMapping) -> bool:
    return mapping._evidence_valid


def _frozen_sha256(mapping: FrozenJsonMapping) -> str:
    digest = mapping._sha256
    if digest is None:
        digest = hashlib.sha256(mapping._canonical_json.encode("utf-8")).hexdigest()
        object.__setattr__(mapping, "_sha256", digest)
    return digest


def deep_copy_contract_value(value: T, *, memo: dict[int, object] | None = None) -> T:
    """Detach a contract value from its producer, keeping ``deepcopy`` semantics.

    Every value ``assert_json_safe`` accepts is supported, including read-only
    mappings that ``copy.deepcopy`` cannot pickle. Python types and subclass
    state are preserved exactly as ``deepcopy`` preserves them, so a producer
    mutating its own object cannot alter an already committed fact. An owner may
    seed a per-export memo with its recursively frozen canonical values; arbitrary
    read-only mapping wrappers are not sufficient proof of immutability.
    """
    return cast(T, _deep_copy_contract_value(value, memo))


def _deep_copy_contract_value(value: object, memo: dict[int, object] | None) -> object:
    """Deep-copy with ``copy.deepcopy`` semantics plus read-only mapping support."""
    if type(value) is FrozenJsonMapping:
        return value
    try:
        return deepcopy(value, dict(memo) if memo is not None else None)
    except TypeError:
        copy_memo: dict[int, Any] = dict(memo) if memo is not None else {}
        _memoize_read_only_mappings(value, copy_memo, set())
        return deepcopy(value, copy_memo)


def _memoize_read_only_mappings(value: object, memo: dict[int, Any], seen: set[int]) -> None:
    """Pre-copy nested read-only mappings, innermost first, into the deepcopy memo."""
    if id(value) in seen or id(value) in memo:
        return
    seen.add(id(value))
    for child in _contract_children(value):
        _memoize_read_only_mappings(child, memo, seen)
    if isinstance(value, MappingProxyType) and id(value) not in memo:
        memo[id(value)] = MappingProxyType(deepcopy(dict(value), memo))


def _contract_children(value: object) -> list[object]:
    """Yield the sub-values a read-only mapping could be nested inside."""
    if value is None or isinstance(value, (str, int, float, bool, bytes)):
        return []
    children: list[object] = []
    if isinstance(value, Mapping):
        children.extend(value.values())
    elif isinstance(value, (tuple, list, set, frozenset)):
        children.extend(value)
    if is_dataclass(value) and not isinstance(value, type):
        children.extend(getattr(value, field.name) for field in fields(value))
    state = getattr(value, "__dict__", None)
    if isinstance(state, dict):
        children.extend(state.values())
    return children


def to_json_value(value: object) -> object:
    """Normalize supported Python values into JSON-compatible values."""
    if value is None:
        return None
    vtype = type(value)
    if vtype in (_TYPE_STR, _TYPE_INT, _TYPE_FLOAT, _TYPE_BOOL):
        return value
    if vtype is FrozenJsonMapping:
        return _frozen_to_json(cast(FrozenJsonMapping, value))
    if vtype is dict:
        return _mapping_to_json(cast("Mapping[Any, object]", value))
    if vtype is tuple or vtype is list:
        return [to_json_value(item) for item in cast("Sequence[object]", value)]
    if isinstance(value, (str, int, float, bool)):
        return value
    if _is_dataclass_type(vtype):
        return _dataclass_to_json(value, vtype)
    if isinstance(value, Mapping):
        return _mapping_to_json(value)
    if isinstance(value, tuple | list):
        return [to_json_value(item) for item in value]
    raise TypeError("Contract value must be JSON-safe.")


def _frozen_to_json(value: FrozenJsonMapping) -> object:
    try:
        if value._has_big_int:
            return loads_json(value._canonical_json)
        return loads_json_fast(value._canonical_json)
    except ValueError:
        return {key: to_json_value(item) for key, item in value.items()}


def _mapping_to_json(value: Mapping[Any, object]) -> dict[Any, object]:
    result: dict[Any, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError("Contract mapping keys must be strings and JSON-safe.")
        result[key] = to_json_value(item)
    return result


def _dataclass_to_json(value: object, vtype: type[object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, omit_unset, omit_none in _dataclass_fields(cast(Any, vtype)):
        item = getattr(value, name)
        if item is UNSET and omit_unset:
            continue
        if item is None and omit_none:
            continue
        result[name] = to_json_value(item)
    return result


def _from_json_value(value: object, target_type: object) -> Any:
    origin = get_origin(target_type)
    args = get_args(target_type)

    if target_type in (Any, object):
        return value
    if origin in (Union, UnionType):
        if value is None and NoneType in args:
            return None
        non_none_args = tuple(arg for arg in args if arg not in (NoneType, Unset))
        if len(non_none_args) == 1:
            return _from_json_value(value, non_none_args[0])
        return value
    if origin is Literal:
        return value
    if origin is tuple:
        item_type = args[0] if args else object
        if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
            raise TypeError("Expected JSON array for tuple field.")
        return tuple(_from_json_value(item, item_type) for item in value)
    if origin is list:
        item_type = args[0] if args else object
        if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
            raise TypeError("Expected JSON array for list field.")
        return [_from_json_value(item, item_type) for item in value]
    if origin in (dict, Mapping):
        value_type = args[1] if len(args) == 2 else object
        if not isinstance(value, Mapping):
            raise TypeError("Expected JSON object for mapping field.")
        return {str(key): _from_json_value(item, value_type) for key, item in value.items()}
    if isinstance(target_type, type) and is_dataclass(target_type):
        return _hydrate_dataclass(value, target_type)
    if target_type in (str, int, float, bool):
        return value
    return value


def _hydrate_dataclass(value: object, target_type: type[Any]) -> Any:
    """Validate field presence before recursively hydrating a dataclass contract."""
    if not isinstance(value, Mapping):
        raise TypeError("Expected JSON object for dataclass field.")
    strict, allowed, specs = _hydrate_meta(cast(Any, target_type))
    if strict:
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unexpected {target_type.__name__} fields: {sorted(unknown)}")
    kwargs: dict[str, object] = {}
    for name, required_json, field_type in specs:
        if name not in value:
            if required_json:
                raise ValueError(f"Missing {target_type.__name__}.{name} in JSON contract.")
            continue
        kwargs[name] = _from_json_value(value[name], field_type)
    return target_type(**kwargs)
