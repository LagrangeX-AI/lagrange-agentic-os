"""Run execution report values and the report-only delivery capability."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, TypeAlias

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import assert_json_safe, freeze_json_mapping, from_json_dict
from lagrange_os.common.time import normalize_iso
from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.harness.session.waiting import RunWaitInterval

ActionExecutionKind = Literal[
    "tool_call",
    "device_action",
    "select_entity",
    "delegate",
    "ask_human",
    "finish",
    "wait",
    "signal",
    "query_operation",
    "cancel_operation",
]
ActionStatus = Literal[
    "accepted",
    "dispatched",
    "executing",
    "completed",
    "failed",
    "cancelled",
]
ExecutionStatusTargetKind = Literal["run"]

_ACTION_EXECUTION_KINDS = {
    "tool_call",
    "device_action",
    "select_entity",
    "delegate",
    "ask_human",
    "finish",
    "wait",
    "signal",
    "query_operation",
    "cancel_operation",
}
_ACTION_STATUSES = {"accepted", "dispatched", "executing", "completed", "failed", "cancelled"}
_TARGET_STATUSES = {
    "run": {"running", "succeeded", "failed", "cancelled"},
}


@dataclass(frozen=True)
class ExecutionStatusRecord:
    """Run status, observed from an original start or terminal report."""

    record_id: str
    run_id: str
    target_kind: ExecutionStatusTargetKind
    target_id: str
    status: str
    source_sequence: int
    created_at: str
    error: StructuredError | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    @classmethod
    def from_record(cls, record: ExecutionRecord) -> ExecutionStatusRecord | None:
        """Observe Run status on the original callback without creating a second report."""
        if isinstance(record, ExecutionStatusRecord):
            return record
        if (
            not isinstance(record, LifecycleRecord)
            or record.phase != "terminal"
            or not record.run_id
        ):
            return None
        result = record.facts["result"]
        if not isinstance(result, Mapping):
            raise ValueError("A terminal report requires the committed Run result.")
        status = result["status"]
        if not isinstance(status, str) or status == "running":
            raise ValueError("A terminal report requires the committed Run status.")
        failure = result.get("error")
        error = from_json_dict(failure, StructuredError) if isinstance(failure, Mapping) else None
        return cls(
            record.record_id,
            record.run_id,
            "run",
            record.run_id,
            status,
            record.source_sequence,
            record.created_at,
            error,
            metadata={
                "output": result["output"],
                "evaluation_input": record.facts.get("evaluation_input"),
                "terminal_world": record.facts.get("terminal_world"),
            },
        )

    def __post_init__(self) -> None:
        if self.source_sequence < 1:
            raise ValueError("ExecutionStatusRecord.source_sequence must be positive.")
        _normalize_timestamp(self, "created_at", "ExecutionStatusRecord.created_at")
        _require_non_empty(self.record_id, "ExecutionStatusRecord.record_id")
        _require_non_empty(self.run_id, "ExecutionStatusRecord.run_id")
        _require_non_empty(self.target_id, "ExecutionStatusRecord.target_id")
        if self.target_kind not in _TARGET_STATUSES:
            raise ValueError("ExecutionStatusRecord.target_kind is invalid.")
        if self.status not in _TARGET_STATUSES[self.target_kind]:
            raise ValueError(f"ExecutionStatusRecord {self.target_kind} target has invalid status.")
        if self.error is not None and self.status not in {"failed", "cancelled"}:
            raise ValueError("ExecutionStatusRecord error requires status 'failed' or 'cancelled'.")
        if self.error is not None:
            object.__setattr__(
                self, "error", replace(self.error, details=freeze_json_mapping(self.error.details))
            )
        assert_json_safe(self.metadata)
        _reject_provider_owned_metadata(self.metadata, "ExecutionStatusRecord.metadata")
        object.__setattr__(self, "metadata", freeze_json_mapping(self.metadata))


@dataclass(frozen=True)
class ActionRecord:
    """Complete current record of one admitted executable action."""

    record_id: str
    run_id: str
    action_id: str
    execution_kind: ActionExecutionKind
    action_type: str
    decision_id: str
    device_id: str | None
    parameters: Mapping[str, object]
    status: ActionStatus
    created_at: str
    source_sequence: int = 0
    updated_at: str | None = None
    result: Mapping[str, object] = field(default_factory=dict)
    error: StructuredError | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)
    not_dispatched: bool = False
    evaluation: Mapping[str, object] | None = None
    operations: tuple[OperationRecord, ...] = ()
    finished_at: str | None = None
    wait_ref: str | None = field(default=None, metadata={"omit_none": True})

    def __post_init__(self) -> None:
        if self.not_dispatched and (
            self.execution_kind not in {"device_action", "tool_call", "delegate"}
            or self.operations
            or self.status not in {"failed", "cancelled"}
        ):
            raise ValueError("Not-dispatched evidence requires a terminal unsuccessful Action.")
        if self.evaluation is not None:
            object.__setattr__(self, "evaluation", freeze_json_mapping(self.evaluation))
        if type(self.source_sequence) is not int or self.source_sequence < 0:
            raise ValueError("ActionRecord.source_sequence must be nonnegative.")
        if self.updated_at is not None:
            _normalize_timestamp(self, "updated_at", "ActionRecord.updated_at")
        if self.finished_at is not None:
            _normalize_timestamp(self, "finished_at", "ActionRecord.finished_at")
        _require_non_empty(self.record_id, "ActionRecord.record_id")
        _require_non_empty(self.run_id, "ActionRecord.run_id")
        _require_non_empty(self.action_id, "ActionRecord.action_id")
        _require_optional_non_empty(self.wait_ref, "ActionRecord.wait_ref")
        if self.wait_ref is not None and self.execution_kind != "wait":
            raise ValueError("Only an admitted WAIT Action can correlate a wait interval.")
        if self.execution_kind not in _ACTION_EXECUTION_KINDS:
            raise ValueError("ActionRecord.execution_kind is invalid.")
        if self.execution_kind == "tool_call" and (
            self.device_id is not None or any(item.ref.kind != "tool" for item in self.operations)
        ):
            raise ValueError("Software Tool Actions carry only their original software execution.")
        if self.execution_kind == "device_action" and any(
            item.ref.kind != "device" for item in self.operations
        ):
            raise ValueError("Device Actions carry only their original device execution.")
        _require_non_empty(self.action_type, "ActionRecord.action_type")
        _require_non_empty(self.decision_id, "ActionRecord.decision_id")
        _require_optional_non_empty(self.device_id, "ActionRecord.device_id")
        if self.status not in _ACTION_STATUSES:
            raise ValueError("ActionRecord.status is invalid.")
        _normalize_timestamp(self, "created_at", "ActionRecord.created_at")
        assert_json_safe(self.parameters)
        assert_json_safe(self.result)
        if self.error is not None:
            object.__setattr__(
                self, "error", replace(self.error, details=freeze_json_mapping(self.error.details))
            )
        assert_json_safe(self.metadata)
        _reject_provider_owned_metadata(self.metadata, "ActionRecord.metadata")
        for name in ("parameters", "result", "metadata"):
            object.__setattr__(self, name, freeze_json_mapping(getattr(self, name)))


def execution_record_id(prefix: str, payload: Mapping[str, object]) -> str:
    """Build a deterministic idempotency identity from one complete record payload."""

    _require_non_empty(prefix, "execution_record_id.prefix")
    assert_json_safe(payload)
    return f"{prefix}:{stable_json_hash(payload)}"


def _normalize_timestamp(record: object, attribute: str, field_name: str) -> None:
    """Replace one frozen record timestamp with its standard Shanghai form.

    Normalizing on ingest keeps ``execution_record_id`` stable when the same
    instant arrives under an equivalent offset.
    """

    value = getattr(record, attribute)
    _require_non_empty(value, field_name)
    object.__setattr__(record, attribute, normalize_iso(value, field_name))


def _require_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")


def _require_optional_non_empty(value: str | None, field_name: str) -> None:
    if value is not None:
        _require_non_empty(value, field_name)


def _reject_provider_owned_metadata(metadata: Mapping[str, object], field_name: str) -> None:
    if "scene_id" in metadata:
        raise ValueError(f"{field_name} must not contain provider-owned scene_id.")


@dataclass(frozen=True)
class DecisionRecord:
    """One original planner input and disposition, including calls without Actions."""

    record_id: str
    run_id: str
    decision_id: str
    source_sequence: int
    created_at: str
    disposition: Mapping[str, object]
    actual_input: Mapping[str, object]
    input_digest: str
    candidate_output: Mapping[str, object] | None = None
    accepted_plan_update: Mapping[str, object] | None = None
    input_schema: str = "lagrange_os.AgentContext.v1"
    mapping_version: str = "lagrange_os.context.v1"
    provenance: Mapping[str, object] = field(default_factory=dict)
    admitted_action_kinds: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("record_id", "run_id", "decision_id", "input_schema", "mapping_version"):
            _require_non_empty(getattr(self, name), f"DecisionRecord.{name}")
        if self.source_sequence < 1:
            raise ValueError("DecisionRecord.source_sequence must be positive.")
        _normalize_timestamp(self, "created_at", "DecisionRecord.created_at")
        if self.actual_input.get("run_id") != self.run_id:
            raise ValueError("Decision input must belong to the same Run.")
        if self.actual_input.get("iteration_id") != self.decision_id:
            raise ValueError("Decision input must identify its original decision.")
        for name in ("candidate_output", "accepted_plan_update"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, freeze_json_mapping(value))
        if self.input_digest != stable_json_hash(self.actual_input):
            raise ValueError("Decision input digest does not match retained content.")
        for name in ("disposition", "actual_input", "provenance"):
            object.__setattr__(self, name, freeze_json_mapping(getattr(self, name)))


@dataclass(frozen=True)
class LifecycleRecord:
    """Original Runtime/Run lifecycle or cleanup fact, independent of diagnostics."""

    record_id: str
    runtime_instance_id: str
    run_id: str | None
    phase: str
    source_sequence: int
    created_at: str
    facts: Mapping[str, object]

    def __post_init__(self) -> None:
        for name in ("record_id", "runtime_instance_id", "phase"):
            _require_non_empty(getattr(self, name), f"LifecycleRecord.{name}")
        _require_optional_non_empty(self.run_id, "LifecycleRecord.run_id")
        if self.source_sequence < 1:
            raise ValueError("LifecycleRecord.source_sequence must be positive.")
        _normalize_timestamp(self, "created_at", "LifecycleRecord.created_at")
        object.__setattr__(self, "facts", freeze_json_mapping(self.facts))


@dataclass(frozen=True)
class RunWaitRecord:
    """Original interval changes committed atomically with their canonical Run facts."""

    record_id: str
    run_id: str
    source_sequence: int
    created_at: str
    source_revision: int
    intervals: tuple[RunWaitInterval, ...]
    active_wait_ref: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.record_id, "RunWaitRecord.record_id")
        _require_non_empty(self.run_id, "RunWaitRecord.run_id")
        _require_optional_non_empty(self.active_wait_ref, "RunWaitRecord.active_wait_ref")
        if type(self.source_sequence) is not int or self.source_sequence < 1:
            raise ValueError("RunWaitRecord.source_sequence must be positive.")
        if type(self.source_revision) is not int or self.source_revision < 1:
            raise ValueError("RunWaitRecord.source_revision must be positive.")
        _normalize_timestamp(self, "created_at", "RunWaitRecord.created_at")
        intervals = tuple(self.intervals)
        if not 1 <= len(intervals) <= 2 or any(
            not isinstance(interval, RunWaitInterval) for interval in intervals
        ):
            raise ValueError("RunWaitRecord requires one or two typed interval changes.")
        if len({interval.wait_ref for interval in intervals}) != len(intervals):
            raise ValueError("RunWaitRecord interval identities must be unique.")
        for interval in intervals:
            interval.validate_owner(self.run_id)
        active = tuple(interval.wait_ref for interval in intervals if interval.ended_at is None)
        if active != (() if self.active_wait_ref is None else (self.active_wait_ref,)):
            raise ValueError("RunWaitRecord active reference must identify its only open interval.")
        object.__setattr__(self, "intervals", intervals)


ExecutionRecord: TypeAlias = (
    ActionRecord | ExecutionStatusRecord | DecisionRecord | LifecycleRecord | RunWaitRecord
)


@dataclass(frozen=True)
class ExecutionRecordResult:
    """Explicit acceptance, responsibility handoff and confirmation for one report."""

    record_id: str
    status: Literal["accepted", "durable", "confirmed", "pending", "rejected"]
    error: StructuredError | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.record_id, "ExecutionRecordResult.record_id")
        if self.status not in {"accepted", "durable", "confirmed", "pending", "rejected"}:
            raise ValueError("ExecutionRecordResult.status is invalid.")
        if self.status == "rejected" and self.error is None:
            raise ValueError("Rejected execution reports require an error.")
        if self.status in {"durable", "confirmed"} and self.error is not None:
            raise ValueError("Transferred execution reports cannot include an error.")

    @property
    def responsibility_transferred(self) -> bool:
        """Return whether durable storage or the final consumer accepted responsibility."""
        return self.status in {"durable", "confirmed"}


class ExecutionRecordSink(Protocol):
    """Report execution facts without world mutation, selection or registration authority."""

    def record_execution(
        self, record: ExecutionRecord, *, timeout_s: float
    ) -> ExecutionRecordResult:
        """Return the actual handoff outcome for the submitted immutable record identity."""
        ...


ExecutionRecordReceiptStatus = Literal[
    "confirmed", "missing", "unconfirmed", "conflict", "unresolved"
]


@dataclass(frozen=True)
class ExecutionRecordReceipt:
    """Evidence read from saved actual responses for one exact report and receiver.

    Only confirmed proves that every original wire has its matching saved ACK.
    Missing and unconfirmed do not prove non-delivery. Reading this evidence
    grants no sending authority and does not renew the original report budget.
    """

    record_id: str
    receiver_id: str
    content_digest: str
    status: ExecutionRecordReceiptStatus
    reason: str | None = None

    def __post_init__(self) -> None:
        for name in ("record_id", "receiver_id", "content_digest"):
            _require_non_empty(getattr(self, name), f"ExecutionRecordReceipt.{name}")
        if self.status not in {"confirmed", "missing", "unconfirmed", "conflict", "unresolved"}:
            raise ValueError("ExecutionRecordReceipt.status is invalid.")
        _require_optional_non_empty(self.reason, "ExecutionRecordReceipt.reason")


class ExecutionRecordReceiptReader(Protocol):
    """Read exact saved ACKs without constructing or calling a sender or finalizer."""

    def read_execution_receipt(
        self, record: ExecutionRecord, *, timeout_s: float
    ) -> ExecutionRecordReceipt:
        """Verify original content, scope, complete wires and actual saved responses.

        The caller owns the reader and fixes its trusted receiver and namespace.
        Each synchronous call is bounded, performs no delivery or wakeup, and
        reports incomplete or unavailable evidence without inventing an ACK.
        """
        ...
