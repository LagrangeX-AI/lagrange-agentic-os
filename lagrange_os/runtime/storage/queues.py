"""Persistent internal Run messaging independent of execution report handoffs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

from lagrange_os.common.serialization import freeze_json_mapping

RunOutboxKind = Literal[
    "signal", "wait_request", "delivery_rejected", "child_terminal", "spawn_child"
]
RunOutboxStatus = Literal["pending", "claimed", "delivered", "cancelled", "rejected"]
RunInboxStatus = Literal["pending", "applied", "rejected"]


def _identities(*values: str) -> None:
    if any(type(value) is not str or not value.strip() for value in values):
        raise ValueError("Internal queue identities must be nonempty strings.")


def _sequence(seq: int, *, first: int) -> None:
    if type(seq) is not int or seq < first:
        raise ValueError("Invalid internal Run queue sequence.")


@dataclass(frozen=True)
class RunOutboxMessage:
    """Immutable cross-Run message published with its source Run transaction."""

    message_id: str
    kind: RunOutboxKind
    source_run_id: str
    target_run_id: str
    payload: Mapping[str, object]
    trigger_action_id: str | None = None
    owner_generation: int = 0

    def __post_init__(self) -> None:
        _identities(self.message_id, self.source_run_id, self.target_run_id)
        if self.source_run_id == self.target_run_id:
            raise ValueError("An internal Outbox message must cross Run scopes.")
        if self.kind not in {
            "signal",
            "wait_request",
            "delivery_rejected",
            "child_terminal",
            "spawn_child",
        }:
            raise ValueError("Unsupported Run Outbox message kind.")
        if self.trigger_action_id is not None:
            _identities(self.trigger_action_id)
        elif self.kind == "spawn_child":
            raise ValueError("A child spawn needs its original Action.")
        if type(self.owner_generation) is not int or self.owner_generation < 0:
            raise ValueError("Invalid Run Outbox owner generation.")
        object.__setattr__(self, "payload", freeze_json_mapping(self.payload))

    def inbox_message(self) -> RunInboxMessage:
        """Preserve the immutable delivery identity when appending to the recipient."""
        if self.kind == "spawn_child":
            raise ValueError("A child spawn must be handled by its registration owner.")
        return RunInboxMessage(self.message_id, self.target_run_id, self.kind, self.payload)


@dataclass(frozen=True)
class RunOutboxEntry:
    """Persisted dispatch state and original cross-Run message."""

    seq: int
    message: RunOutboxMessage
    status: RunOutboxStatus
    attempts: int
    retry_at: str | None
    last_error: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class RunOutboxUpdate:
    """Compare and settle an original child spawn in its parent's transaction."""

    seq: int
    expected: Literal["pending", "claimed"]
    status: Literal["claimed", "delivered", "cancelled", "rejected"]
    error: str | None = None

    def __post_init__(self) -> None:
        _sequence(self.seq, first=1)
        transitions = {"pending": {"claimed", "cancelled"}, "claimed": {"delivered", "rejected"}}
        if self.status not in transitions.get(self.expected, set()):
            raise ValueError("Invalid child spawn disposition.")


@dataclass(frozen=True)
class RunInboxMessage:
    """Immutable input addressed to a Run and deduplicated by its original identity."""

    idempotency_key: str
    target_run_id: str
    kind: str
    payload: Mapping[str, object]

    def __post_init__(self) -> None:
        _identities(self.idempotency_key, self.target_run_id, self.kind)
        object.__setattr__(self, "payload", freeze_json_mapping(self.payload))


@dataclass(frozen=True)
class RunInboxEntry:
    """Persisted input and its processing disposition in the recipient's sequence."""

    seq: int
    message: RunInboxMessage
    status: RunInboxStatus
    created_at: str
    applied_at: str | None = None


@dataclass(frozen=True)
class RunInboxUpdate:
    """Settle the current pending input in the same transaction as recipient facts."""

    seq: int
    status: Literal["applied", "rejected"]
    target_run_id: str | None = None

    def __post_init__(self) -> None:
        _sequence(self.seq, first=1)
        if self.status not in {"applied", "rejected"}:
            raise ValueError("Inbox disposition must be terminal.")
        if self.target_run_id is not None:
            _identities(self.target_run_id)

    def recipient(self, runtime_instance_id: str, run_id: str | None) -> str:
        """Use the Runtime identity for its unbound anomaly recipient."""
        if run_id is not None and self.target_run_id in {None, run_id}:
            return run_id
        if run_id is None and self.target_run_id == runtime_instance_id:
            return runtime_instance_id
        raise ValueError("Inbox disposition belongs to another scope.")


@dataclass(frozen=True)
class ReadRunOutbox:
    """Read pending dispatches in sequence, optionally scoped to the source Run."""

    after: int = 0
    limit: int = 128

    def __post_init__(self) -> None:
        _sequence(self.after, first=0)
        _limit(self.limit)


@dataclass(frozen=True)
class ReadRunInbox:
    """Read pending inputs in sequence, optionally scoped to the target Run."""

    after: int = 0
    limit: int = 128

    def __post_init__(self) -> None:
        _sequence(self.after, first=0)
        _limit(self.limit)


def _limit(limit: int) -> None:
    if type(limit) is not int or not 1 <= limit <= 128:
        raise ValueError("Run queue reads require a limit between 1 and 128.")
