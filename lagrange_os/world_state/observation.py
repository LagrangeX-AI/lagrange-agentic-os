"""Immutable device observations and explicit, item-level delivery results."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from datetime import timezone
from types import MappingProxyType
from typing import Literal, Mapping

from runtime_trace import extract, inject

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import freeze_json_mapping, to_json_dict
from lagrange_os.common.time import parse_iso

MAX_OBSERVATION_BYTES = 1024 * 1024
MAX_SOURCE_GENERATION_ORDER = 2**63 - 1


def observation_time(value: str, field_name: str) -> str:
    """Validate the wall clock via Core, retaining up to nine fractional digits in UTC."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    parts = re.fullmatch(r"(.{19})(?:\.([0-9]{1,9}))?(Z|[+-][0-9]{2}:[0-9]{2})", value)
    if parts is None:
        raise ValueError(f"{field_name} requires a timestamp with a timezone.")
    whole, fraction, zone = parts.groups()
    utc = parse_iso(whole + zone, field_name).astimezone(timezone.utc)
    digits = (fraction or "").rstrip("0")
    suffix = "." + digits.ljust((len(digits) + 2) // 3 * 3, "0") if digits else ""
    return utc.replace(tzinfo=None).isoformat() + suffix + "Z"


@dataclass(frozen=True)
class ObservationSource:
    """Authenticated producer identity, independent of the observed device."""

    kind: Literal["device", "os"]
    id: str

    def __post_init__(self) -> None:
        if self.kind not in {"device", "os"}:
            raise ValueError("ObservationSource.kind is not supported.")
        _nonempty(self.id, "ObservationSource.id")


@dataclass(frozen=True)
class Observation:
    """One original complete device group sample or sampling error.

    Producers supply the source event identity, generation, optional sequence
    and original timestamps. Device sources supply their persistent generation
    order. OS sources use the authorized Scene epoch. The sink supplies trusted
    Scene, Runtime, Run and Action identities separately.
    Exactly one of payload/error is required. Payload, error details and trace
    carrier are copied and frozen; trace fields are diagnostic only.
    """

    event_id: str
    device_id: str
    state_group: str
    source: ObservationSource
    source_generation: str
    schema_version: str
    observed_at: str
    sampled_at: str
    payload: Mapping[str, object] | None = None
    error: StructuredError | None = None
    source_sequence: int | None = None
    source_generation_order: int | None = field(default=None, metadata={"omit_none": True})
    trace_context: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("event_id", "device_id", "state_group", "source_generation", "schema_version"):
            _nonempty(getattr(self, name), f"Observation.{name}")
        if not isinstance(self.source, ObservationSource):
            raise TypeError("Observation.source must be an ObservationSource.")
        order = self.source_generation_order
        if self.source.kind == "device" and (
            type(order) is not int or not 1 <= order <= MAX_SOURCE_GENERATION_ORDER
        ):
            raise ValueError("Device Observation.source_generation_order must be a positive int64.")
        if self.source.kind == "os" and order is not None:
            raise ValueError("OS Observation source order comes from its Scene epoch.")
        if self.source_sequence is not None and (
            not isinstance(self.source_sequence, int)
            or isinstance(self.source_sequence, bool)
            or self.source_sequence < 0
        ):
            raise ValueError("Observation.source_sequence must be a nonnegative integer.")
        if (self.payload is None) == (self.error is None):
            raise ValueError("Observation requires exactly one payload or sampling error.")
        if self.payload is not None:
            object.__setattr__(self, "payload", freeze_json_mapping(self.payload))
        if self.error is not None:
            if not isinstance(self.error, StructuredError):
                raise TypeError("Observation.error must be a StructuredError.")
            object.__setattr__(
                self, "error", replace(self.error, details=freeze_json_mapping(self.error.details))
            )
        for name in ("observed_at", "sampled_at"):
            object.__setattr__(
                self, name, observation_time(getattr(self, name), f"Observation.{name}")
            )
        carrier: dict[str, str] = {}
        try:
            inject(carrier, ctx=extract(self.trace_context))
        except Exception:  # noqa: BLE001 - diagnostic failures cannot reject business facts.
            carrier.clear()
        object.__setattr__(self, "trace_context", MappingProxyType(carrier))
        business = to_json_dict(self)
        business.pop("trace_context")
        encoded = json.dumps(business, allow_nan=False).encode("utf-8")
        if len(encoded) > MAX_OBSERVATION_BYTES:
            raise ValueError("Observation exceeds the retained sample size limit.")


@dataclass(frozen=True)
class ObservationContext:
    """Trusted identity frozen by Runtime when accepting an observation.

    Binding identity is supplied by trusted composition and is never derived
    from a connection generation. Run and Action are real local OS identities;
    adapters translate them without changing this original context.
    """

    scene_id: str
    scene_epoch: int
    runtime_instance_id: str
    binding_id: str
    run_id: str | None = None
    action_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("scene_id", "runtime_instance_id", "binding_id"):
            _nonempty(getattr(self, name), f"ObservationContext.{name}")
        if (
            not isinstance(self.scene_epoch, int)
            or isinstance(self.scene_epoch, bool)
            or self.scene_epoch < 1
        ):
            raise ValueError("ObservationContext.scene_epoch must be a positive integer.")
        for name in ("run_id", "action_id"):
            value = getattr(self, name)
            if value is not None:
                _nonempty(value, f"ObservationContext.{name}")
        if self.action_id is not None and self.run_id is None:
            raise ValueError("An observation Action requires its original Run.")


@dataclass(frozen=True)
class ObservationBinding:
    """Trusted source permission for one device binding and finite group set.

    App composition provides these values. Ordinary device bindings permit only
    their registered source and groups. Runtime creates the internal grant for
    OS-owned runtime status.
    """

    binding_id: str
    device_id: str
    source: ObservationSource
    state_groups: frozenset[str]
    reliable_groups: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        _nonempty(self.binding_id, "ObservationBinding.binding_id")
        _nonempty(self.device_id, "ObservationBinding.device_id")
        if not isinstance(self.source, ObservationSource):
            raise TypeError("ObservationBinding.source must be an ObservationSource.")
        for name in ("state_groups", "reliable_groups"):
            groups = getattr(self, name)
            if not isinstance(groups, frozenset | tuple | list | set):
                raise TypeError(f"ObservationBinding.{name} must be a collection of names.")
            for group in groups:
                _nonempty(group, f"ObservationBinding.{name} item")
            object.__setattr__(self, name, frozenset(groups))


@dataclass(frozen=True)
class ObservationAuthority:
    """Original permission values retained by trusted App composition.

    This snapshot grants no execution permission and authenticates no sender.
    Recovery must obtain it from the original trusted registration, never from
    a sample's claimed identities. Current scope authorization remains external.
    """

    binding: ObservationBinding
    context: ObservationContext

    def __post_init__(self) -> None:
        if not isinstance(self.binding, ObservationBinding) or not isinstance(
            self.context, ObservationContext
        ):
            raise TypeError("Observation authority requires typed binding and context.")
        if self.binding.binding_id != self.context.binding_id:
            raise ValueError("Observation authority names different original bindings.")

    def check(
        self, observation: Observation, *, allow_runtime_status: bool = False
    ) -> ObservationReceipt | None:
        """Return a fixed permission rejection, or None; perform no I/O or admission."""
        if not isinstance(observation, Observation):
            raise TypeError("Observation authority requires an Observation.")
        reason = None
        if (
            observation.device_id != self.binding.device_id
            or observation.source != self.binding.source
            or observation.state_group not in self.binding.state_groups
        ):
            reason = "source_or_group_denied"
        elif observation.state_group == "device_runtime_status" and (
            not allow_runtime_status
            or observation.source.kind != "os"
            or observation.source.id != self.context.runtime_instance_id
        ):
            reason = "reserved_group"
        if reason is None:
            return None
        return ObservationReceipt(
            observation.event_id,
            "rejected",
            StructuredError(
                f"world_state.observation.{reason}",
                f"Observation authority rejected this item: {reason}.",
                source="runtime",
            ),
        )


@dataclass(frozen=True)
class ObservationReceipt:
    """Correlate one delivery outcome without asserting world visibility.

    accepted means memory acceptance only; durable means downstream ownership.
    pending retains uncertain or incomplete delivery. A missing prerequisite
    may be repaired by its original owner; wrong identities are rejected without
    such a prerequisite. Retrying always retains the original event and context.
    """

    event_id: str
    status: Literal["accepted", "durable", "rejected", "pending"]
    error: StructuredError | None = None
    prerequisite: Literal["runtime", "run", "action"] | None = None

    def __post_init__(self) -> None:
        _nonempty(self.event_id, "ObservationReceipt.event_id")
        if self.status not in {"accepted", "durable", "rejected", "pending"}:
            raise ValueError("ObservationReceipt.status is invalid.")
        if self.error is not None and not isinstance(self.error, StructuredError):
            raise TypeError("ObservationReceipt.error must be a StructuredError.")
        if self.status == "rejected" and self.error is None:
            raise ValueError("Rejected observations require a reason.")
        if self.status in {"accepted", "durable"} and self.error is not None:
            raise ValueError("Accepted/durable observations cannot carry an error.")
        if self.prerequisite not in {None, "runtime", "run", "action"}:
            raise ValueError("ObservationReceipt.prerequisite is invalid.")
        if self.prerequisite is not None and self.status not in {"pending", "rejected"}:
            raise ValueError("Only incomplete delivery can require a prerequisite.")


def _nonempty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
