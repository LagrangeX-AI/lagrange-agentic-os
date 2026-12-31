"""Serializable disposition of one planning call, without execution authority."""

from dataclasses import dataclass
from typing import Literal, Mapping, get_args

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import freeze_json_mapping
from lagrange_os.common.time import normalize_iso
from lagrange_os.harness.loop.decision import AgentDecision

ProposalStatus = Literal["planning", "accepted", "waited", "discarded", "rejected", "failed"]
ProposalReason = Literal[
    "input_changed",
    "control_invalidated",
    "not_called",
    "read_only_exception",
    "invalid_proposal",
    "capacity_exceeded",
    "no_progress",
    "model_failed",
    "outcome_not_proven",
]


def proposal_action_digest(
    run_id: str, iteration_id: str, input_revision: int, decision: Mapping[str, object]
) -> str:
    """Identify one original proposal action independently of subsequent policy constraints."""
    if not run_id or not iteration_id or type(input_revision) is not int or input_revision < 0:
        raise ValueError("A proposal needs its original Run, iteration and input revision.")
    return stable_json_hash(
        {
            "run_id": run_id,
            "iteration_id": iteration_id,
            "input_revision": input_revision,
            "decision": decision,
        }
    )


@dataclass(frozen=True)
class ProposalRecord:
    """Record a call's disposition; group and Operation facts own execution results."""

    iteration_id: str
    input_revision: int
    status: ProposalStatus
    reason_code: ProposalReason | None = None
    error: StructuredError | None = None
    plan_committed: bool = False
    group_id: str | None = None
    action_ids: tuple[str, ...] = ()
    decisions: tuple[AgentDecision, ...] = ()
    accepted_at: str | None = None
    wake_after_s: float | None = None
    wake_token: str | None = None
    wake_due_at: str | None = None
    actual_input: Mapping[str, object] | None = None
    candidate_output: Mapping[str, object] | None = None
    accepted_plan_update: Mapping[str, object] | None = None
    disposition_revision: int = 0
    source_sequence: int = 0
    created_at: str | None = None
    control_generation: int | None = None
    finish_confirmed: bool = False
    signal_receipt_action_id: str | None = None
    input_schema: str = "lagrange_os.AgentContext.v1"
    mapping_version: str = "lagrange_os.context.v1"

    @property
    def repeats_signal(self) -> bool:
        """Whether this proposal observed an earlier immutable delivery receipt."""
        return self.signal_receipt_action_id is not None and self.action_ids != (
            self.signal_receipt_action_id,
        )

    @property
    def call_was_skipped(self) -> bool:
        """Whether original dispatch confirmed that this stored input never reached next."""
        return self.status == "discarded" and self.reason_code == "not_called"

    @property
    def adopted_input_ids(self) -> tuple[str, ...]:
        """Return declared consumption backed by the original accepted proposal. ACK is explicit."""
        if self.status not in ("accepted", "waited") or self.candidate_output is None:
            return ()
        if self.decisions and self.decisions[0].kind == "finish" and not self.finish_confirmed:
            return ()
        ids = self.candidate_output.get("applied_input_ids", ())
        return tuple(ids) if isinstance(ids, (list, tuple)) else ()

    @property
    def requires_recomputation(self) -> bool:
        """Whether this input still needs a call under current execution authority."""
        return self.status == "discarded" and self.reason_code in {
            "control_invalidated",
            "not_called",
        }

    def __post_init__(self) -> None:
        for value in (self.input_schema, self.mapping_version):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("ProposalRecord input schema and mapping must be non-empty.")
        if self.created_at is not None:
            object.__setattr__(
                self, "created_at", normalize_iso(self.created_at, "ProposalRecord.created_at")
            )
        if self.source_sequence < 0:
            raise ValueError("ProposalRecord.source_sequence must be nonnegative.")
        if self.control_generation is not None and (
            type(self.control_generation) is not int or self.control_generation < 0
        ):
            raise ValueError("ProposalRecord.control_generation must be nonnegative.")
        for name in ("candidate_output", "accepted_plan_update"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, freeze_json_mapping(value))
        if self.actual_input is not None:
            object.__setattr__(self, "actual_input", freeze_json_mapping(self.actual_input))
        if not self.iteration_id.strip() or self.input_revision < 0:
            raise ValueError("ProposalRecord requires an iteration identity and nonnegative input.")
        if self.status not in get_args(ProposalStatus):
            raise ValueError("Unsupported ProposalRecord.status.")
        if self.reason_code is not None and self.reason_code not in get_args(ProposalReason):
            raise ValueError("Unsupported ProposalRecord.reason_code.")
        if self.reason_code == "not_called" and (
            self.status != "discarded"
            or self.candidate_output is not None
            or self.error is not None
            or self.accepted_at is not None
            or self.group_id is not None
            or self.action_ids
        ):
            raise ValueError("An uncalled proposal cannot contain provider or admission results.")
        if len(self.action_ids) != len(self.decisions):
            raise ValueError("ProposalRecord action identities must align with accepted decisions.")
        if len(set(self.action_ids)) != len(self.action_ids) or any(
            not action_id.strip() for action_id in self.action_ids
        ):
            raise ValueError("ProposalRecord action identities must be unique and non-empty.")
        if self.accepted_at is not None:
            object.__setattr__(
                self, "accepted_at", normalize_iso(self.accepted_at, "ProposalRecord.accepted_at")
            )
        if self.group_id is not None and not self.group_id.strip():
            raise ValueError("ProposalRecord.group_id must be non-empty when provided.")
