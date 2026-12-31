"""Bounded Run fact values and finite domain intents; no storage or control ownership."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from math import isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.operation_evidence import (
    DeviceCloseEvidence,
    DeviceStopEvidence,
    OperationSourceEvidence,
)
from lagrange_os.common.serialization import (
    UNSET,
    Unset,
    deep_copy_contract_value,
    freeze_json_mapping,
)
from lagrange_os.common.time import normalize_iso
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.evaluation.contracts import RunAssessment
from lagrange_os.harness.governance.guardrails import GuardrailEscalationRef
from lagrange_os.harness.loop.plan import RunPlan
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.loop.signals import RunMailbox
from lagrange_os.harness.loop.wake import WakeReservation
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
    OperationTransition,
)
from lagrange_os.harness.operations.effect_verification import (
    AppDeviceEffectInference,
    DeviceEffectVerification,
)
from lagrange_os.harness.recovery.contracts import RecoveryHumanVerification
from lagrange_os.harness.session.decision_groups import DecisionGroup, DecisionResult
from lagrange_os.harness.session.run import (
    TERMINAL_RUN_STATUSES,
    ExecutionMode,
    RunResult,
    RunStatus,
)
from lagrange_os.harness.session.run_controls import RunControls
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.session.waiting import RunWaitInterval

if TYPE_CHECKING:
    from lagrange_os.harness.session.state_port import RunControlSnapshot


@dataclass(frozen=True)
class RunHeader:
    """Persistable current scalar facts, excluding process permissions and historical tables."""

    run_id: str
    status: RunStatus
    iteration_index: int
    profile: str
    execution_mode: ExecutionMode
    parent_run_id: str | None = None
    trigger_action_id: str | None = None
    controls: RunControls = field(default_factory=RunControls)
    guardrail_review_escalations: tuple[GuardrailEscalationRef, ...] = ()
    last_error: StructuredError | None = None
    extension_snapshot_id: str | None = None
    active_plan: RunPlan | None = None
    evaluation_input: Mapping[str, object] | None = None
    terminal_world: Mapping[str, object] | None = None
    latest_assessment: RunAssessment | None = None
    assessment_feedback_revision: int = 0
    recovery_anomalies: tuple[AnomalyReport, ...] = ()
    recovery_verifications: tuple[RecoveryHumanVerification, ...] = ()
    soft_anomalies: tuple[AnomalyReport, ...] = ()
    execution_deadline_at: str | None = None
    wake_reservation: WakeReservation | None = None
    control_calls: int = 0
    planning_input_revision: int = 1
    planning_consumed_revision: int = 0
    planning_non_result_revision: int = 1
    metadata: Mapping[str, object] = field(default_factory=dict)
    mailbox: RunMailbox = field(default_factory=RunMailbox)
    loop_feedback_revision: int = 0
    confirmed_finish_iteration_id: str | None = None
    base_soft_deadline_at: str | None = None
    hard_delegate_deadline_at: str | None = None
    root_paused_offset_at_start: float = 0.0
    paused_budget_total_s: float = 0.0
    budget_version: int = 0
    waiting: RunWaitInterval | None = None

    def __post_init__(self) -> None:
        if self.waiting is not None:
            self.waiting.validate_owner(self.run_id)
        for name in ("run_id", "profile"):
            require_identity(getattr(self, name))
        for name in ("iteration_index", "assessment_feedback_revision", "control_calls"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"RunHeader.{name} must be a nonnegative integer.")
        for name in ("metadata", "evaluation_input", "terminal_world"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, freeze_json_mapping(value))
        _normalize_budget(self)
        _validate_header_invariants(self)

    @classmethod
    def from_state(cls, state: RunState) -> RunHeader:
        """Capture scalar facts at the explicit full-state ingestion boundary."""
        return cls(
            **{descriptor.name: getattr(state, descriptor.name) for descriptor in fields(cls)}
        )

    def local_state(self) -> RunState:
        """Create bounded inputs to existing domain rules, excluding large retained evidence."""
        values = {descriptor.name: getattr(self, descriptor.name) for descriptor in fields(self)}
        values.update(metadata={}, evaluation_input=None, terminal_world=None, mailbox=RunMailbox())
        return RunState(**values)

    def export(self) -> RunState:
        """Build scalar export fields; the caller adds the explicitly requested fact tables."""
        return RunState(
            **{descriptor.name: getattr(self, descriptor.name) for descriptor in fields(self)}
        )

    def validate_transition(self, previous: RunHeader, result: RunResult | None) -> None:
        """Reject identity changes, terminal regression and mismatched result facts."""
        immutable = ("run_id", "profile", "execution_mode", "parent_run_id", "trigger_action_id")
        if any(getattr(self, name) != getattr(previous, name) for name in immutable):
            raise ValueError("Run identity and accepted configuration cannot change.")
        if (
            previous.extension_snapshot_id is not None
            and self.extension_snapshot_id != previous.extension_snapshot_id
        ):
            raise ValueError("Actual extension activation identity cannot change.")
        if previous.status in TERMINAL_RUN_STATUSES and self.status != previous.status:
            raise ValueError("Terminal Run status cannot regress.")
        if (
            previous.status in TERMINAL_RUN_STATUSES
            and self.confirmed_finish_iteration_id != previous.confirmed_finish_iteration_id
        ):
            raise ValueError("Terminal finish identity cannot change.")
        for name in (
            "planning_input_revision",
            "planning_consumed_revision",
            "planning_non_result_revision",
        ):
            if getattr(self, name) < getattr(previous, name):
                raise ValueError("Planning revisions cannot regress.")
        if result is not None and (result.run_id, result.status) != (self.run_id, self.status):
            raise ValueError("Run state/result identity or status mismatch.")
        if self.status in TERMINAL_RUN_STATUSES and (result is None or result.completed_at is None):
            raise ValueError("Terminal Run requires a completed result.")
        _validate_budget_transition(previous, self)


_BUDGET_BASELINES = (
    "base_soft_deadline_at",
    "hard_delegate_deadline_at",
    "root_paused_offset_at_start",
)


def _normalize_budget(header: RunHeader) -> None:
    for key in ("execution_deadline_at", "base_soft_deadline_at", "hard_delegate_deadline_at"):
        value = getattr(header, key)
        if value is not None:
            object.__setattr__(header, key, normalize_iso(value, f"RunHeader.{key}"))
    for key in ("root_paused_offset_at_start", "paused_budget_total_s"):
        value = getattr(header, key)
        if type(value) not in {float, int} or not isfinite(value) or value < 0:
            raise ValueError(f"RunHeader.{key} must be finite and nonnegative.")
    if type(header.budget_version) is not int or header.budget_version < 0:
        raise ValueError("RunHeader.budget_version must be a nonnegative integer.")
    if header.parent_run_id is None:
        if header.root_paused_offset_at_start or header.hard_delegate_deadline_at:
            raise ValueError("Root Runs cannot have an inherited deadline or budget offset.")
    elif header.budget_version or header.paused_budget_total_s:
        raise ValueError("Only the Root Run owns cumulative budget credit.")


def _validate_budget_transition(before: RunHeader, after: RunHeader) -> None:
    if before.base_soft_deadline_at is not None and any(
        getattr(after, key) != getattr(before, key) for key in _BUDGET_BASELINES
    ):
        raise ValueError("Original Run budget baselines cannot change.")
    if after.budget_version == before.budget_version:
        if after.paused_budget_total_s != before.paused_budget_total_s:
            raise ValueError("Run budget credit requires a new version.")
    elif (
        after.budget_version != before.budget_version + 1
        or after.paused_budget_total_s <= before.paused_budget_total_s
    ):
        raise ValueError("Run budget credit must increase at the next version.")


@dataclass(frozen=True)
class RunFactSlice:
    """An isolated read set at one revision, with only required index entries.

    An absent key means unread; an explicit None/zero means proven absent. Group
    operation indexes contain the complete membership of each requested group.
    Summary counts and local control facts are supplied by their respective owners.
    """

    header: RunHeader
    result: RunResult | None
    revision: int
    control: RunControlSnapshot
    operations: Mapping[str, OperationRecord | None] = field(default_factory=dict)
    groups: Mapping[str, DecisionGroup | None] = field(default_factory=dict)
    proposals: Mapping[str, ProposalRecord | None] = field(default_factory=dict)
    latest_group_id: str | None = None
    group_operation_ids: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    responsibility_counts: Mapping[tuple[str | int, ...], int] = field(default_factory=dict)
    proposal_counts: Mapping[int, int] = field(default_factory=dict)
    latest_proposals: Mapping[int, ProposalRecord | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            self.revision != self.control.state_revision
            or self.header.run_id != self.control.run_id
        ):
            raise ValueError("Run fact slice and control summary must address one revision.")
        if type(self.revision) is not int:
            object.__setattr__(self, "revision", deep_copy_contract_value(self.revision))
        if self.latest_group_id is not None and type(self.latest_group_id) is not str:
            object.__setattr__(
                self, "latest_group_id", deep_copy_contract_value(self.latest_group_id)
            )
        for name in ("header", "result", "control"):
            object.__setattr__(self, name, deep_copy_contract_value(getattr(self, name)))
        for name in ("operations", "groups", "proposals", "latest_proposals"):
            object.__setattr__(
                self, name, MappingProxyType(deep_copy_contract_value(dict(getattr(self, name))))
            )
        for name in ("group_operation_ids", "responsibility_counts", "proposal_counts"):
            mapping = getattr(self, name)
            detached = (
                dict(mapping)
                if _is_plain_index_mapping(name, mapping)
                else deep_copy_contract_value(dict(mapping))
            )
            object.__setattr__(self, name, MappingProxyType(detached))


def _is_plain_index_mapping(name: str, mapping: Mapping[object, object]) -> bool:
    if name == "proposal_counts":
        return all(type(k) is int and type(v) is int for k, v in mapping.items())
    if name == "group_operation_ids":
        return all(
            type(k) is str and type(v) is tuple and all(type(item) is str for item in v)
            for k, v in mapping.items()
        )
    return all(
        type(k) is tuple and type(v) is int and all(type(item) in (str, int) for item in k)
        for k, v in mapping.items()
    )


def replace_fact_slice_control(facts: RunFactSlice, control: RunControlSnapshot) -> RunFactSlice:
    """Return a slice with an updated control summary, sharing detached fact tables."""
    if facts.revision != control.state_revision or facts.header.run_id != control.run_id:
        raise ValueError("Run fact slice and control summary must address one revision.")
    cloned = object.__new__(RunFactSlice)
    copied_control = deep_copy_contract_value(control)
    for descriptor in fields(RunFactSlice):
        value = copied_control if descriptor.name == "control" else getattr(facts, descriptor.name)
        object.__setattr__(cloned, descriptor.name, value)
    return cloned


def _validate_header_invariants(header: RunHeader) -> None:
    if (header.parent_run_id is None) != (header.trigger_action_id is None):
        raise ValueError("RunState.parent_run_id and trigger_action_id must be provided together.")
    if header.parent_run_id is not None and not header.parent_run_id.strip():
        raise ValueError("RunState.parent_run_id must be non-empty when provided.")
    if header.trigger_action_id is not None and not header.trigger_action_id.strip():
        raise ValueError("RunState.trigger_action_id must be non-empty when provided.")
    if not 0 <= header.planning_consumed_revision <= header.planning_input_revision:
        raise ValueError("RunState planning consumed revision exceeds input revision.")
    if not 0 <= header.planning_non_result_revision <= header.planning_input_revision:
        raise ValueError("RunState planning non-result revision exceeds input revision.")
    if header.recovery_verifications and header.parent_run_id is not None:
        raise ValueError("Stop verification associations belong to the root Run.")
    if header.recovery_anomalies:
        anomaly_ids = tuple(item.anomaly_id for item in header.recovery_anomalies)
        if len(set(anomaly_ids)) != len(anomaly_ids):
            raise ValueError("Recovery anomaly identities must be unique.")
    if header.recovery_verifications:
        request_ids = tuple(item.request_id for item in header.recovery_verifications)
        if len(set(request_ids)) != len(request_ids):
            raise ValueError("Recovery verification request identities must be unique.")
        operation_ids = tuple(item.operation_id for item in header.recovery_verifications)
        if len(set(operation_ids)) != len(operation_ids):
            raise ValueError("Recovery verification Operation identities must be unique.")


@dataclass(frozen=True)
class RunFactChanges:
    """Validated replacements only; persistence and index publication belong to the backend."""

    header: RunHeader | None = None
    result: RunResult | None = None
    result_changed: bool = False
    operations: tuple[OperationRecord, ...] = ()
    groups: tuple[DecisionGroup, ...] = ()
    proposals: tuple[ProposalRecord, ...] = ()
    wait_intervals: tuple[RunWaitInterval, ...] = ()


@dataclass(frozen=True)
class MergeOperation:
    """Arbitrate original execution evidence with the canonical Operation."""

    record: OperationRecord
    reject_conflict: bool = False
    only_if_absent: bool = False


@dataclass(frozen=True)
class ApplyOperationUpdate:
    """Re-arbitrate original source evidence against the current canonical Operation."""

    update: OperationStatusUpdate
    reject_conflict: bool = False
    mode: Literal["remote", "local_uncertainty", "retained_stop"] = "remote"


@dataclass(frozen=True)
class ApplyDeviceStop:
    """Receive verified physical stop against the original device dispatch and sealed final."""

    operation: OperationRef
    proof: DeviceStopEvidence | DeviceCloseEvidence


@dataclass(frozen=True)
class ApplyDeviceEffectVerification:
    """Attach human effect proof while retaining the original sealed device evidence."""

    operation: OperationRef
    proof: DeviceEffectVerification


@dataclass(frozen=True)
class ApplyAppDeviceEffectInference:
    """Attach independent App inference while retaining the original provider record."""

    operation: OperationRef
    proof: AppDeviceEffectInference


@dataclass(frozen=True)
class MarkToolInvocationExited:
    """Retain actual software invoke exit independently of provider result ordering."""

    operation: OperationRef


@dataclass(frozen=True)
class RecordDeviceQueryRead:
    """Retain Runtime's successful claimed physical read, never a provider assertion."""

    operation: OperationRef
    result_digest: str
    source_evidence: OperationSourceEvidence | None = None


@dataclass(frozen=True)
class ApplyOperationTransition:
    """Apply a domain transition against its exact current fact."""

    current: OperationRecord
    transition: OperationTransition


@dataclass(frozen=True)
class RegisterOperation:
    """Register execution once; repeated registration must retain the original reference."""

    operation: OperationRef


@dataclass(frozen=True)
class RegisterApproval:
    """Register one approval against the exact decisions reviewed by governance."""

    operation: OperationRef
    association: GuardrailEscalationRef
    group: DecisionGroup


@dataclass(frozen=True)
class RetireUndispatchedAction:
    """Retire a sealed original Action that never obtained actual invocation permission."""

    group_id: str
    decision_index: int


@dataclass(frozen=True)
class RetireUndispatchedOperation:
    """Control has sealed the original call without ever granting dispatch permission."""

    operation: OperationRef
    retire_action: bool = True
    error: StructuredError | None = None


@dataclass(frozen=True)
class BindOperation:
    """Bind the original pending Operation to its device once."""

    operation: OperationRef


@dataclass(frozen=True)
class PutGroup:
    """Accept or refine a DecisionGroup, optionally through reviewed admission."""

    group: DecisionGroup
    reviewed: bool = False


@dataclass(frozen=True)
class DiscardUncalledProposal:
    """Retire the original planner input after its call was denied before dispatch."""

    iteration_id: str
    input_revision: int


@dataclass(frozen=True)
class RetainProposalOutput:
    """Actual planner return for its original input; never reopens admission."""

    iteration_id: str
    input_revision: int
    candidate_output: Mapping[str, object] | None
    error: StructuredError | None = None


@dataclass(frozen=True)
class RetainEvaluationOutput:
    """Actual evaluator return retained independently of current admission authority."""

    assessment: RunAssessment


@dataclass(frozen=True)
class SetActionResult:
    """Arbitrate one original Action return against its current group and Operation."""

    group_id: str
    result: DecisionResult


@dataclass(frozen=True)
class ClaimDispatch:
    """Claim an original Decision and atomically retain a pure local finish result."""

    group_id: str
    decision_index: int
    finish_result: DecisionResult | None = None


@dataclass(frozen=True)
class PutProposal:
    """Retain a planning-call disposition without changing its original input."""

    record: ProposalRecord


@dataclass(frozen=True)
class SetPlan:
    """Replace or clear display intent using the domain normalization rule."""

    plan: RunPlan | None


@dataclass(frozen=True)
class SetEvaluationInput:
    """Fix the actual evaluation input before the provider call."""

    actual_input: Mapping[str, object]


@dataclass(frozen=True)
class SetAssessment:
    """Retain original assessment evidence and bounded failure feedback."""

    assessment: RunAssessment


@dataclass(frozen=True)
class InvalidateAssessment:
    """Invalidate fixed finish input or its assessment without rewriting original evidence."""

    evaluation_id: str
    error: StructuredError


@dataclass(frozen=True)
class SetRunOutcome:
    """Apply one status/result pair; omitted last_error preserves its previous value."""

    status: RunStatus
    result: RunResult | None = None
    last_error: StructuredError | None | Unset = UNSET
    confirmed_finish_iteration_id: str | None = None


@dataclass(frozen=True)
class SetExtensionSnapshot:
    """Publish the original actual factory activation exactly once."""

    snapshot_id: str

    def __post_init__(self) -> None:
        require_identity(self.snapshot_id)


@dataclass(frozen=True)
class SetExecutionDeadline:
    """Fix or tighten an absolute deadline; process monotonic clocks are never persisted."""

    deadline_at: str


@dataclass(frozen=True)
class InitializeExecutionBudget:
    """Fix the original soft and hard baselines for this Run exactly once."""

    base_soft_deadline_at: str
    hard_delegate_deadline_at: str | None = None
    root_paused_offset_at_start: float = 0.0


@dataclass(frozen=True)
class CreditPausedBudget:
    """Confirm one cumulative Root-only credit at its original budget version."""

    budget_version: int
    paused_budget_total_s: float


@dataclass(frozen=True)
class RecordSoftAnomaly:
    """Accept one newer anomaly revision as ordinary planning feedback."""

    report: AnomalyReport


@dataclass(frozen=True)
class RecordRecoveryAnomaly:
    """Retain ordered recovery evidence, without creating a local execution gate."""

    report: AnomalyReport


@dataclass(frozen=True)
class SetMailbox:
    """Replace the mailbox derived from this exact Run revision."""

    mailbox: RunMailbox


@dataclass(frozen=True)
class ConfirmLoopFeedback:
    """Acknowledge the exact durable proposal disposition returned to the loop."""

    revision: int


@dataclass(frozen=True)
class AcknowledgeInputs:
    """Acknowledge identities durably applied by the receiving loop."""

    message_ids: tuple[str, ...]


@dataclass(frozen=True)
class SetWake:
    """Replace the original reservation intent, without creating a timer."""

    reservation: WakeReservation | None


@dataclass(frozen=True)
class CountControlCall:
    """Charge one already admitted control invocation."""


@dataclass(frozen=True)
class SetIteration:
    """Record the nonnegative planning iteration index."""

    index: int


@dataclass(frozen=True)
class SetPlanning:
    """Advance explicit planning revisions, coalescing effective result updates."""

    consumed_revision: int | None = None
    input_revision: int | None = None
    non_result_revision: int | None = None


@dataclass(frozen=True)
class SetRecoveryEvidence:
    """Save recovery causes and human associations, never process permissions or a cycle."""

    anomalies: tuple[AnomalyReport, ...]
    verifications: tuple[RecoveryHumanVerification, ...]


@dataclass(frozen=True)
class SetEscalations:
    """Replace the original guardrail approval associations."""

    escalations: tuple[GuardrailEscalationRef, ...]


@dataclass(frozen=True)
class SetMetadata:
    """Replace detached JSON metadata."""

    metadata: Mapping[str, object]


@dataclass(frozen=True)
class RetireUnissuedDecisions:
    """Close only the listed groups using their complete related Operation read sets."""

    group_ids: tuple[str, ...]
    error: StructuredError


RunChange = (
    MergeOperation
    | ApplyOperationUpdate
    | ApplyDeviceStop
    | ApplyDeviceEffectVerification
    | ApplyAppDeviceEffectInference
    | MarkToolInvocationExited
    | RecordDeviceQueryRead
    | ApplyOperationTransition
    | RegisterOperation
    | RegisterApproval
    | RetireUndispatchedAction
    | RetireUndispatchedOperation
    | BindOperation
    | PutGroup
    | SetActionResult
    | DiscardUncalledProposal
    | RetainProposalOutput
    | RetainEvaluationOutput
    | ClaimDispatch
    | PutProposal
    | SetPlan
    | SetEvaluationInput
    | SetAssessment
    | InvalidateAssessment
    | SetRunOutcome
    | SetExtensionSnapshot
    | SetExecutionDeadline
    | InitializeExecutionBudget
    | CreditPausedBudget
    | RecordSoftAnomaly
    | RecordRecoveryAnomaly
    | SetMailbox
    | AcknowledgeInputs
    | ConfirmLoopFeedback
    | SetWake
    | CountControlCall
    | SetIteration
    | SetPlanning
    | SetRecoveryEvidence
    | SetEscalations
    | SetMetadata
    | RetireUnissuedDecisions
)


@dataclass(frozen=True)
class RunChanges:
    """Ordered finite domain intents with an explicit original time; never executable callbacks."""

    changes: tuple[RunChange, ...]
    occurred_at: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "occurred_at", normalize_iso(self.occurred_at, "RunChanges.occurred_at")
        )


@dataclass(frozen=True)
class RunReadSet:
    """Finite lookup request; relational expansion remains pinned to the same revision."""

    operation_ids: tuple[str, ...] = ()
    group_ids: tuple[str, ...] = ()
    proposal_ids: tuple[str, ...] = ()
    related_group_ids: tuple[str, ...] = ()
    include_latest_group: bool = False
    proposal_revisions: tuple[int, ...] = ()
    responsibility_ids: tuple[tuple[str | int, ...], ...] = ()


def required_run_reads(changes: RunChanges) -> RunReadSet:
    """Select direct intent identities; expand original associations after this first read."""
    operations: dict[str, None] = {}
    groups: dict[str, None] = {}
    proposals: dict[str, None] = {}
    related: dict[str, None] = {}
    revisions: dict[int, None] = {}
    latest = False
    for change in changes.changes:
        ref = _operation_ref(change)
        if ref is not None:
            operations[ref.operation_id] = None
            if ref.decision_group_id is not None:
                groups[ref.decision_group_id] = None
                if isinstance(change, RetireUndispatchedOperation) and change.retire_action:
                    related[ref.decision_group_id] = None
        if isinstance(change, ApplyOperationUpdate):
            operations[change.update.operation_id] = None
        elif isinstance(change, (PutGroup, RegisterApproval)):
            groups[change.group.group_id] = None
            related[change.group.group_id] = None
            if change.group.iteration_id is not None:
                proposals[change.group.iteration_id] = None
            latest = True
        elif isinstance(change, SetActionResult):
            groups[change.group_id] = None
            related[change.group_id] = None
            if change.result.operation is not None:
                operations[change.result.operation.operation_id] = None
        elif isinstance(change, (ClaimDispatch, RetireUndispatchedAction)):
            groups[change.group_id] = None
            related[change.group_id] = None
        elif isinstance(change, (DiscardUncalledProposal, RetainProposalOutput)):
            proposals[change.iteration_id] = None
            revisions[change.input_revision] = None
        elif isinstance(change, RetainEvaluationOutput):
            groups[change.assessment.evaluation_id] = None
            related[change.assessment.evaluation_id] = None
        elif isinstance(change, SetEvaluationInput):
            group_id = change.actual_input.get("finish_group_id")
            if not isinstance(group_id, str):
                raise ValueError("Evaluation input requires its original finish group identity.")
            require_identity(group_id)
            groups[group_id] = None
            related[group_id] = None
        elif isinstance(change, PutProposal):
            proposals[change.record.iteration_id] = None
            revisions[change.record.input_revision] = None
        elif isinstance(change, (SetAssessment, InvalidateAssessment)):
            key = (
                change.assessment.evaluation_id
                if isinstance(change, SetAssessment)
                else change.evaluation_id
            )
            groups[key] = None
            related[key] = None
            latest = True
        elif isinstance(change, RetireUnissuedDecisions):
            groups.update(dict.fromkeys(change.group_ids))
            related.update(dict.fromkeys(change.group_ids))
            latest = True
        elif isinstance(change, SetEscalations):
            operations.update(dict.fromkeys(item.operation_id for item in change.escalations))
        elif isinstance(change, SetPlanning) and change.input_revision is not None:
            revisions[change.input_revision] = None
    return RunReadSet(
        tuple(operations),
        tuple(groups),
        tuple(proposals),
        tuple(related),
        latest,
        tuple(revisions),
        _direct_responsibilities(changes),
    )


def _direct_responsibilities(changes: RunChanges) -> tuple[tuple[str | int, ...], ...]:
    from lagrange_os.harness.session.planning import operation_responsibility_key

    responsibilities: dict[tuple[str | int, ...], None] = {}
    for change in changes.changes:
        ref = _operation_ref(change)
        if ref is not None:
            responsibilities[operation_responsibility_key(ref)] = None
    return tuple(responsibilities)


def _operation_ref(change: RunChange) -> OperationRef | None:
    if isinstance(change, MergeOperation):
        return change.record.ref
    if isinstance(change, ApplyOperationTransition):
        return change.current.ref
    if isinstance(
        change,
        (
            ApplyDeviceStop,
            ApplyDeviceEffectVerification,
            ApplyAppDeviceEffectInference,
            BindOperation,
            RegisterOperation,
            RegisterApproval,
            RetireUndispatchedOperation,
            MarkToolInvocationExited,
            RecordDeviceQueryRead,
        ),
    ):
        return change.operation
    return None


def _result_operation(change: RunChange) -> OperationRecord | None:
    if isinstance(change, MergeOperation):
        return change.record
    if isinstance(change, ApplyOperationTransition):
        return change.transition.record
    if isinstance(
        change, (BindOperation, RegisterOperation, RegisterApproval, RetireUndispatchedOperation)
    ):
        return OperationRecord(ref=change.operation)
    return None


def _group_proposal_unlinked(group_id: str, facts: RunFactSlice | None) -> bool:
    if facts is None:
        return True
    if group_id not in facts.groups:
        return True
    group = facts.groups[group_id]
    if group is None or group.iteration_id is None:
        return False
    if group.iteration_id not in facts.proposals:
        return True
    proposal = facts.proposals[group.iteration_id]
    return proposal is not None and proposal.group_id != group.group_id


def _change_touches_proposals(change: RunChange, facts: RunFactSlice | None) -> bool:
    if isinstance(change, (PutProposal, DiscardUncalledProposal, RetainProposalOutput)):
        return True
    if isinstance(change, SetAssessment):
        return not change.assessment.succeeded
    if isinstance(
        change, (InvalidateAssessment, RetireUndispatchedAction, RetireUnissuedDecisions)
    ):
        return True
    if isinstance(change, RetireUndispatchedOperation):
        return change.retire_action
    if isinstance(change, PutGroup):
        if change.group.iteration_id is None:
            return False
        if facts is None or change.group.iteration_id not in facts.proposals:
            return True
        proposal = facts.proposals[change.group.iteration_id]
        return proposal is not None and proposal.group_id != change.group.group_id
    if isinstance(change, (SetActionResult, ClaimDispatch)):
        return _group_proposal_unlinked(change.group_id, facts)
    if isinstance(change, RetainEvaluationOutput):
        return _group_proposal_unlinked(change.assessment.evaluation_id, facts)
    if isinstance(change, SetEvaluationInput):
        group_id = change.actual_input.get("finish_group_id")
        return isinstance(group_id, str) and _group_proposal_unlinked(group_id, facts)
    return False


def _change_planning_bump(change: RunChange, facts: RunFactSlice | None) -> tuple[int, bool]:
    """Return ``(explicit_bumps, may_bump_in_finish)`` for one domain intent."""
    from lagrange_os.harness.session.planning import (
        decision_planning_facts,
        operation_planning_fact,
    )

    if isinstance(change, RecordSoftAnomaly):
        return 1, False
    if isinstance(change, SetAssessment):
        return int(not change.assessment.succeeded and change.assessment.error is None), False
    if isinstance(change, InvalidateAssessment):
        return 1, False
    if isinstance(
        change,
        (
            ApplyOperationUpdate,
            ApplyDeviceStop,
            ApplyDeviceEffectVerification,
            ApplyAppDeviceEffectInference,
            ApplyOperationTransition,
            RecordDeviceQueryRead,
            RetireUndispatchedOperation,
            RetireUndispatchedAction,
            RetireUnissuedDecisions,
            RecordRecoveryAnomaly,
            SetRecoveryEvidence,
        ),
    ):
        return 0, True
    if isinstance(change, MergeOperation):
        if facts is not None and change.record.ref.operation_id in facts.operations:
            existing = facts.operations[change.record.ref.operation_id]
            if change.only_if_absent and existing is not None:
                return 0, False
            return 0, operation_planning_fact(change.record) != operation_planning_fact(existing)
        return 0, not (change.only_if_absent and operation_planning_fact(change.record) is None)
    if isinstance(change, (BindOperation, RegisterOperation, RegisterApproval)):
        return 0, operation_planning_fact(OperationRecord(ref=change.operation)) is not None
    if isinstance(change, PutGroup):
        if facts is not None and change.group.group_id in facts.groups:
            existing_group = facts.groups[change.group.group_id]
            return 0, decision_planning_facts(existing_group) != decision_planning_facts(
                change.group
            )
        return 0, bool(decision_planning_facts(change.group))
    if isinstance(change, SetActionResult):
        result = change.result
        return 0, (
            result.operation is None and result.kind != "finish" and result.status != "pending"
        )
    return 0, False


def _proposal_revisions_for_changes(
    base: RunReadSet,
    changes: RunChanges,
    planning_input_revision: int,
    facts: RunFactSlice | None = None,
) -> tuple[int, ...]:
    revisions = dict.fromkeys(base.proposal_revisions)
    touches_proposals = False
    explicit_bumps = 0
    finish_bump = False
    explicit_starts: list[int] = [planning_input_revision]
    for change in changes.changes:
        if isinstance(change, SetPlanning) and change.input_revision is not None:
            explicit_starts.append(change.input_revision)
        touches_proposals = touches_proposals or _change_touches_proposals(change, facts)
        explicit, finish = _change_planning_bump(change, facts)
        explicit_bumps += explicit
        finish_bump = finish_bump or finish
    if touches_proposals:
        revisions[planning_input_revision] = None
    max_bump = max(explicit_bumps, int(finish_bump))
    if max_bump > 0:
        for start in dict.fromkeys(explicit_starts):
            for offset in range(1, max_bump + 1):
                revisions[start + offset] = None
    return tuple(revisions)


def planning_run_reads(changes: RunChanges, planning_input_revision: int) -> RunReadSet:
    """Select direct intents and exact planning indexes reachable by these changes."""
    base = required_run_reads(changes)
    return replace(
        base,
        proposal_revisions=_proposal_revisions_for_changes(base, changes, planning_input_revision),
    )


def expand_run_reads(
    facts: RunFactSlice, changes: RunChanges, *, requested: RunReadSet | None = None
) -> RunReadSet:
    """Request related identities and scalar indexes without scanning historical tables.

    A supplied request includes direct intents and any dispatch or report reads.
    Extra records in a reused slice never introduce new dependencies.
    Repeat only while requested keys are missing, preserving ``facts.revision``.
    A backend must report a revision conflict instead of combining newer reads.
    """
    from lagrange_os.harness.session.planning import operation_responsibility_key

    base = requested if requested is not None else required_run_reads(changes)
    revisions = _proposal_revisions_for_changes(
        base, changes, facts.header.planning_input_revision, facts
    )
    operations = dict.fromkeys(base.operation_ids)
    groups = dict.fromkeys(base.group_ids)
    proposals = dict.fromkeys(base.proposal_ids)
    related = dict.fromkeys(base.related_group_ids)
    responsibilities = dict.fromkeys(base.responsibility_ids)
    touched_groups = dict.fromkeys((*base.group_ids, *base.related_group_ids))
    registering_approvals = all(isinstance(change, RegisterApproval) for change in changes.changes)
    for change in changes.changes:
        if isinstance(change, RegisterApproval):
            operations.update(
                dict.fromkeys(
                    item.operation_id for item in facts.header.guardrail_review_escalations
                )
            )
        record = _result_operation(change)
        if record is not None:
            responsibilities[operation_responsibility_key(record.ref)] = None
    for group_id in related:
        operations.update(dict.fromkeys(facts.group_operation_ids.get(group_id, ())))
    for operation_id in operations:
        record = facts.operations.get(operation_id)
        if record is not None:
            if record.ref.decision_group_id is not None:
                groups[record.ref.decision_group_id] = None
                touched_groups[record.ref.decision_group_id] = None
            # Registration only inspects peer Operations. Its own index is in the direct reads.
            if not registering_approvals:
                responsibilities[operation_responsibility_key(record.ref)] = None
    if base.include_latest_group and facts.latest_group_id is not None:
        groups[facts.latest_group_id] = None
    for group_id in touched_groups:
        group = facts.groups.get(group_id)
        if group is not None and group.iteration_id is not None:
            proposals[group.iteration_id] = None
    return RunReadSet(
        tuple(operations),
        tuple(groups),
        tuple(proposals),
        tuple(related),
        base.include_latest_group,
        revisions,
        tuple(responsibilities),
    )


def require_identity(value: str) -> None:
    """Reject blank or subclass identities at the canonical fact boundary."""
    if type(value) is not str or not value.strip():
        raise ValueError("Canonical identity must be a nonempty plain string.")
