"""Structural and planar geometry checks for the OS static map boundary."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from types import NoneType, UnionType
from typing import get_args, get_origin, get_type_hints


def require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty text.")


def require_finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number.")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field_name} must be finite.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite.")
    return result


def string_tuple(values: tuple[str, ...], field_name: str) -> tuple[str, ...]:
    if not isinstance(values, (tuple, list)):
        raise TypeError(f"{field_name} must be a sequence of strings.")
    result = tuple(values)
    for value in result:
        require_text(value, field_name)
    if len(set(result)) != len(result):
        raise ValueError(f"{field_name} contains duplicate values.")
    return result


def check_mapping_fields(value: object, target: object) -> None:
    """Reject unknown OS dataclass fields before shared JSON hydration.

    This is only the closed OS map schema, not an external format parser.
    Primitive validation remains in each value object's constructor.
    """
    args = get_args(target)
    if get_origin(target) is UnionType:
        if value is not None:
            choices = tuple(arg for arg in args if arg is not NoneType)
            if len(choices) > 1 and isinstance(value, Mapping):
                choices = tuple(
                    kind
                    for kind in choices
                    if isinstance(kind, type)
                    and is_dataclass(kind)
                    and set(value) <= {item.name for item in fields(kind)}
                )
                if len(choices) != 1:
                    raise ValueError("Map geometry requires one unambiguous shape.")
            check_mapping_fields(value, choices[0])
    elif get_origin(target) is tuple and isinstance(value, (list, tuple)):
        for item in value:
            check_mapping_fields(item, args[0])
    elif isinstance(target, type) and is_dataclass(target) and isinstance(value, Mapping):
        known = {item.name for item in fields(target)}
        if unknown := set(value) - known:
            raise ValueError(f"{target.__name__} has unknown fields: {sorted(unknown)}.")
        hints = get_type_hints(target)
        for name, item in value.items():
            check_mapping_fields(item, hints[name])


def validate_polygon(vertices: tuple[tuple[float, float], ...]) -> None:
    if len(vertices) < 3 or len(set(vertices)) != len(vertices):
        raise ValueError("MapPolygon requires at least three distinct vertices, without closure.")
    edges = tuple(zip(vertices, (*vertices[1:], vertices[0])))
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in edges)
    if not math.isfinite(area) or area == 0:
        raise ValueError("MapPolygon must have finite nonzero area.")
    for index, (start, end) in enumerate(edges):
        for other_index in range(index + 1, len(edges)):
            if other_index == index + 1 or (index == 0 and other_index == len(edges) - 1):
                continue
            if _segments_intersect(start, end, *edges[other_index]):
                raise ValueError("MapPolygon edges must not intersect.")
    for index, vertex in enumerate(vertices):
        previous = vertices[index - 1]
        following = vertices[(index + 1) % len(vertices)]
        if _orientation(previous, vertex, following) == 0 and _on_segment(
            previous, following, vertex
        ):
            raise ValueError("MapPolygon adjacent edges must not overlap.")


def _orientation(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: tuple[float, float], point: tuple[float, float], b: tuple[float, float]) -> bool:
    return min(a[0], b[0]) <= point[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= point[1] <= max(
        a[1], b[1]
    )


def _segments_intersect(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]
) -> bool:
    abc, abd = _orientation(a, b, c), _orientation(a, b, d)
    cda, cdb = _orientation(c, d, a), _orientation(c, d, b)
    if ((abc > 0 > abd) or (abd > 0 > abc)) and ((cda > 0 > cdb) or (cdb > 0 > cda)):
        return True
    return any(
        orientation == 0 and _on_segment(start, point, end)
        for orientation, start, point, end in (
            (abc, a, c, b),
            (abd, a, d, b),
            (cda, c, a, d),
            (cdb, c, b, d),
        )
    )
