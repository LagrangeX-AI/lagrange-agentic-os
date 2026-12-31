"""Global id helpers shared across OS layers."""

from __future__ import annotations

from uuid import uuid4


def new_global_id(prefix: str) -> str:
    """Return a globally unique id with a non-empty semantic prefix."""

    if not prefix.strip():
        raise ValueError("new_global_id prefix must be non-empty.")
    return f"{prefix}_{uuid4().hex}"
