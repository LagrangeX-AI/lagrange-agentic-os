"""Freeze the exact decision input without recursively retaining prior inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from types import MappingProxyType

from lagrange_os.common.evidence_limits import (
    MAX_ACTUAL_INPUT_BYTES,
    EvidenceLimitError,
)
from lagrange_os.common.serialization import (
    FrozenJsonMapping,
    _frozen_evidence_valid,
    _frozen_utf8_size,
    to_json_dict,
)
from lagrange_os.harness.context.contracts import AgentContext


def freeze_agent_context_with_evidence(
    context: AgentContext,
) -> tuple[AgentContext, FrozenJsonMapping]:
    """Return the deeply read-only typed context and its immutable wire evidence."""
    if not isinstance(context, AgentContext):
        raise TypeError("Decision input must be AgentContext.")
    payload = to_json_dict(context)
    evidence = FrozenJsonMapping(payload)
    if not _frozen_evidence_valid(evidence):
        raise ValueError("Evidence contains invalid string or nesting.")
    if _frozen_utf8_size(evidence) > MAX_ACTUAL_INPUT_BYTES:
        raise EvidenceLimitError(evidence, MAX_ACTUAL_INPUT_BYTES)
    frozen = _freeze_value(context)
    if not isinstance(frozen, AgentContext):
        raise TypeError("Decision input must be AgentContext.")
    return frozen, evidence


def freeze_agent_context(context: AgentContext) -> AgentContext:
    """Return an isolated, deeply read-only view with the same typed contracts.

    No external reads occur here. A provider receives this exact value, and its
    JSON representation is retained before ``next`` starts. Nested mappings and
    sequences cannot be mutated to rewrite the supplied input.
    """
    frozen, _ = freeze_agent_context_with_evidence(context)
    return frozen


def _freeze_value(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value,
            **{
                item.name: _freeze_value(getattr(value, item.name))
                for item in fields(value)
                if item.init
            },
        )
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_value(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_value(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("Decision input contains a non-contract value.")
