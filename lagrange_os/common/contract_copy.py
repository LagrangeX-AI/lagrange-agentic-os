"""Detach canonical inputs without executing producer copy or reconstruction hooks."""

import copyreg
from collections import ChainMap, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from types import BuiltinFunctionType, FunctionType, MappingProxyType
from typing import TypeVar, cast

from lagrange_os.common.serialization import (
    FrozenJsonMapping,
    Unset,
    deep_copy_contract_value,
)

_T = TypeVar("_T")
_PROTOCOLS = (
    "__deepcopy__",
    "__reduce__",
    "__reduce_ex__",
    "__getstate__",
    "__setstate__",
    "__getnewargs_ex__",
    "__getnewargs__",
    "__new__",
)
_EXACT_SAFE_LEAVES = frozenset({type(None), str, int, float, bool, FrozenJsonMapping, Unset})
_BUILTINS = {type(None), dict, list, tuple, str, int, float, bool}
_STANDARD = {*_BUILTINS, object, MappingProxyType, ChainMap, defaultdict}


class UnsupportedCopyProtocol(TypeError):
    """A producer supplied reconstruction code that cannot guarantee input isolation."""


def copy_contract_input(value: _T) -> _T:
    """Validate and detach one typed contract graph before retaining or submitting it.

    Standard containers, supported mappings and ordinary dataclasses retain their
    types and internal aliases. Producer reconstruction hooks are rejected before
    invocation. Immutable JSON evidence is shared; no facts or history are cached.
    """
    _validate(value, set())
    return deep_copy_contract_value(value)


def _validate(value: object, seen: set[int]) -> None:
    vtype = type(value)
    if vtype in _EXACT_SAFE_LEAVES:
        return
    obj_id = id(value)
    if obj_id in seen:
        return
    seen.add(obj_id)
    if vtype is tuple or vtype is list:
        for item in cast("Sequence[object]", value):
            _validate(item, seen)
        return
    if vtype is dict or vtype is MappingProxyType:
        for k, v in cast("Mapping[object, object]", value).items():
            _validate(k, seen)
            _validate(v, seen)
        return
    _validate_protocols(vtype)
    children = _instance_state(value) if isinstance(value, (str, int, float)) else _children(value)
    for child in children:
        _validate(child, seen)


def _validate_protocols(cls: type[object]) -> None:
    # Builtins use deepcopy's direct copiers before consulting copyreg.
    if cls in copyreg.dispatch_table and cls not in _BUILTINS:
        raise UnsupportedCopyProtocol("Custom input copy/reconstruction protocols are unsupported.")
    for base in cls.__mro__:
        if base in _STANDARD:
            continue
        for name in _PROTOCOLS:
            implementation = base.__dict__.get(name)
            if implementation is None or _namedtuple_protocol(base, name, implementation):
                continue
            if getattr(implementation, "__module__", None) != "dataclasses":
                raise UnsupportedCopyProtocol(
                    "Custom input copy/reconstruction protocols are unsupported."
                )


def _namedtuple_protocol(base: type[object], name: str, implementation: object) -> bool:
    if not issubclass(base, tuple):
        return False
    if name == "__getnewargs__":
        return getattr(implementation, "__module__", None) == "collections"
    if name != "__new__" or not isinstance(base.__dict__.get("_fields"), tuple):
        return False
    constructor = (
        implementation.__func__ if isinstance(implementation, staticmethod) else implementation
    )
    return getattr(getattr(constructor, "__code__", None), "co_filename", None) == "<string>"


def _children(value: object) -> list[object]:
    children: list[object] = []
    if isinstance(value, Mapping):
        children.extend(value.keys())
        children.extend(value.values())
    elif isinstance(value, (tuple, list)):
        children.extend(value)
    elif not is_dataclass(value):
        raise TypeError("Unsupported contract input type.")
    if is_dataclass(value) and not isinstance(value, type):
        children.extend(getattr(value, descriptor.name) for descriptor in fields(value))
    if isinstance(value, defaultdict) and value.default_factory is not None:
        if not isinstance(value.default_factory, (type, FunctionType, BuiltinFunctionType)):
            children.append(value.default_factory)
    children.extend(_instance_state(value))
    return children


def _instance_state(value: object) -> list[object]:
    children: list[object] = []
    for base in type(value).__mro__:
        slots = base.__dict__.get("__slots__", ())
        slots = (slots,) if isinstance(slots, str) else slots
        for slot in slots:
            if slot in {"__dict__", "__weakref__"}:
                continue
            attribute = (
                f"_{base.__name__.lstrip('_')}{slot}"
                if slot.startswith("__") and not slot.endswith("__")
                else slot
            )
            if hasattr(value, attribute):
                children.append(getattr(value, attribute))
    state = getattr(value, "__dict__", None)
    if isinstance(state, dict):
        children.extend(state.values())
    return children
