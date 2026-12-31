"""Immutable Run-to-Run inputs, correlated waits and delivery receipts."""

from dataclasses import dataclass, field
from typing import Literal, Mapping

from lagrange_os.common.evidence_limits import evidence_size
from lagrange_os.common.serialization import freeze_json_mapping, to_json_dict


def _key(value: str) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError("Run message identities must be nonempty and bounded.")


@dataclass(frozen=True)
class WaitRequirement:
    """Identify a missing parent input or the original owned Action result."""

    __strict_json_fields__ = True

    source: Literal["parent", "action"]
    name: str
    work_item: str
    round_id: str
    action_id: str | None = None

    def __post_init__(self) -> None:
        if self.source not in {"parent", "action"} or (self.source == "action") != (
            self.action_id is not None
        ):
            raise ValueError("Only an Action wait must name an original Action.")
        for value in (self.name, self.work_item, self.round_id):
            _key(value)
        if self.action_id is not None:
            _key(self.action_id)


@dataclass(frozen=True)
class SignalPayload:
    """Deliver a small immutable value or fixed-version business reference."""

    __strict_json_fields__ = True

    target: str
    message_id: str
    name: str
    work_item: str
    round_id: str
    schema_version: str
    payload: Mapping[str, object] = field(default_factory=dict)
    wait_ref: str | None = None

    def __post_init__(self) -> None:
        for value in (
            self.target,
            self.message_id,
            self.name,
            self.work_item,
            self.round_id,
            self.schema_version,
        ):
            _key(value)
        if self.message_id.startswith("os:"):
            raise ValueError("OS-generated wait notifications own the os: message namespace.")
        if self.wait_ref is not None:
            _key(self.wait_ref)
        object.__setattr__(self, "payload", freeze_json_mapping(self.payload))
        if evidence_size(self.to_mapping()) > 8192:
            raise ValueError("Signal exceeds 8 KiB. Supply a fixed-version reference.")

    def to_mapping(self) -> dict[str, object]:
        return to_json_dict(self)


@dataclass(frozen=True)
class RunInput:
    """Canonical receiver-scoped message visible until explicit consumption."""

    message_id: str
    kind: Literal["signal", "wait_request", "delivery_rejected"]
    sender_run_id: str
    target_run_id: str
    name: str
    work_item: str
    round_id: str
    schema_version: str
    payload: Mapping[str, object]
    wait_ref: str | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", freeze_json_mapping(self.payload))


@dataclass(frozen=True)
class ActiveWait:
    """Current logical wait. The first admitted wait Action owns its identity."""

    wait_ref: str
    reason: str
    waiting_for: tuple[WaitRequirement, ...]
    input_revision: int


@dataclass(frozen=True)
class SignalReceipt:
    """Immutable accepted identity retained after target consumption or closure."""

    message: RunInput
    action_id: str


@dataclass(frozen=True)
class RunMailbox:
    """Bounded by Run intake limits. ACK preserves each original for reconciliation."""

    active_wait: ActiveWait | None = None
    inputs: tuple[RunInput, ...] = ()
    consumed: tuple[str, ...] = ()
    receipts: tuple[SignalReceipt, ...] = ()
    # Receiver-side (message_id, wait_ref) links for signals sent without a reference.
    early_offers: tuple[tuple[str, str], ...] = ()

    @property
    def pending(self) -> tuple[RunInput, ...]:
        consumed = set(self.consumed)
        return tuple(message for message in self.inputs if message.message_id not in consumed)
