"""Typed execution storage, immutable originals and version-specific handoff contracts.

Domain transformations are computed by Harness before submission. Backends check
identity, expected revisions and atomicity, never execution permission or recovery.
"""

from __future__ import annotations

from dataclasses import dataclass, field, is_dataclass, replace
from typing import Literal, Mapping, Protocol, TypeAlias, get_args

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import FrozenJsonMapping, freeze_json_mapping
from lagrange_os.common.time import normalize_iso
from lagrange_os.extensions.contracts import ExtensionSnapshot, RuntimeExtensionSnapshot
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.evaluation.contracts import RunAssessment
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.harness.orchestration.sub_agents import DelegateRequest
from lagrange_os.harness.session.decision_groups import DecisionGroup
from lagrange_os.harness.session.facts import RunFactChanges, RunFactSlice, RunHeader, RunReadSet
from lagrange_os.harness.session.reporting import ExecutionRecord
from lagrange_os.harness.session.run import RunResult, RunSpec
from lagrange_os.harness.session.state_port import RunStateSnapshot
from lagrange_os.runtime.contracts.execution import (
    ChildRunRegistration,
    ChildRunRegistrationResult,
    RootRunRegistration,
    RunRegistrationResult,
    RuntimeRegistration,
    RuntimeRegistrationResult,
)
from lagrange_os.runtime.contracts.run_binding import RunBinding
from lagrange_os.runtime.profiles.profile import RuntimeProfile
from lagrange_os.runtime.storage.identity import (
    STORAGE_SCHEMA_VERSION as STORAGE_SCHEMA_VERSION,
)
from lagrange_os.runtime.storage.identity import (
    StorageLocator as StorageLocator,
)
from lagrange_os.runtime.storage.identity import (
    StorageNamespace,
)
from lagrange_os.runtime.storage.queues import (
    ReadRunInbox,
    ReadRunOutbox,
    RunInboxEntry,
    RunInboxMessage,
    RunInboxUpdate,
    RunOutboxEntry,
    RunOutboxMessage,
    RunOutboxUpdate,
)

StorageMode = Literal["read_write", "read_only", "delivery"]


@dataclass(frozen=True)
class StorageScope:
    """A Runtime namespace and optional owning Run; None identifies Runtime facts."""

    runtime_instance_id: str
    run_id: str | None = None

    def __post_init__(self) -> None:
        _identity(self.runtime_instance_id)
        if self.run_id is not None:
            _identity(self.run_id)


@dataclass(frozen=True)
class ExpectedRevision:
    """Expected current fact revision; None requires that this scope is absent."""

    run_id: str | None
    revision: int | None

    def __post_init__(self) -> None:
        if self.run_id is not None:
            _identity(self.run_id)
        if self.revision is not None:
            _nonnegative(self.revision)


@dataclass(frozen=True)
class RuntimeFacts:
    """Adopted fixed Profile and actual Runtime construction snapshot, never live resources."""

    profile: RuntimeProfile
    snapshot: RuntimeExtensionSnapshot | None = None
    unbound_anomalies: tuple[AnomalyReport, ...] = ()
    recovery_budget: Mapping[str, object] | None = None
    revoked_starts: Mapping[str, object] = field(default_factory=dict)
    released_isolations: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.released_isolations, FrozenJsonMapping):
            for source, isolation_id in self.released_isolations.items():
                _identity(source)
                _identity(isolation_id)
        object.__setattr__(
            self, "released_isolations", freeze_json_mapping(self.released_isolations)
        )
        for key, value in self.revoked_starts.items():
            _identity(key)
            if not isinstance(value, Mapping) or set(value) != {
                "digest",
                "execution_generation",
                "reset_id",
                "root_run_id",
            }:
                raise ValueError("A revoked Start requires its exact original identity.")
            _identity(value["digest"])
            _identity(value["reset_id"])
            _positive(value["execution_generation"])
            if value["root_run_id"] is not None:
                _identity(value["root_run_id"])
        object.__setattr__(self, "revoked_starts", freeze_json_mapping(self.revoked_starts))
        if self.snapshot is not None and self.snapshot.profile != self.profile.name:
            raise ValueError("Runtime snapshot and adopted Profile differ.")
        if self.recovery_budget is not None:
            values = dict(self.recovery_budget)
            if set(values) != {
                "budget_id",
                "scope_id",
                "purpose",
                "started_at",
                "deadline_at",
                "attempt_limit",
                "attempts",
                "deadline_delivered",
            }:
                raise ValueError(
                    "Runtime recovery budget must retain its original complete finite shape."
                )
            if values["purpose"] != "recovery" or type(values["deadline_delivered"]) is not bool:
                raise ValueError(
                    "Runtime recovery budget contains an invalid purpose or deadline marker."
                )
            for key in ("budget_id", "scope_id"):
                _identity(values[key])
            attempt_limit = _nonnegative(values["attempt_limit"])
            attempts = _nonnegative(values["attempts"])
            if attempt_limit < 1 or attempts > attempt_limit:
                raise ValueError("Runtime recovery attempts exceed their original finite budget.")
            started_at = normalize_iso(
                _identity(values["started_at"]), "RuntimeFacts.recovery_budget.started_at"
            )
            deadline_at = normalize_iso(
                _identity(values["deadline_at"]), "RuntimeFacts.recovery_budget.deadline_at"
            )
            if deadline_at < started_at:
                raise ValueError("Runtime recovery deadline cannot precede its original start.")
            values.update(started_at=started_at, deadline_at=deadline_at)
            object.__setattr__(self, "recovery_budget", freeze_json_mapping(values))


@dataclass(frozen=True)
class RunRegistration:
    """Original accepted request and lineage; construction snapshots may arrive later."""

    header: RunHeader
    spec: RunSpec | None
    created_at: str
    result: RunResult | None = None
    snapshot: ExtensionSnapshot | None = None
    delegate: DelegateRequest | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "created_at", normalize_iso(self.created_at, "RunRegistration.created_at")
        )
        if (self.spec is None) == (self.delegate is None):
            raise ValueError("Registration requires one original root spec or governed delegation.")
        if self.spec is not None and self.spec.profile != self.header.profile:
            raise ValueError("Registered request and Run Profile differ.")
        if (self.header.parent_run_id is None) != (self.header.trigger_action_id is None):
            raise ValueError("Child registration requires both parent and trigger Action.")
        if self.delegate is not None and (
            self.header.run_id,
            self.header.parent_run_id,
            self.header.trigger_action_id,
        ) != (
            self.delegate.child_run_id,
            self.delegate.parent_run_id,
            self.delegate.trigger_action_id,
        ):
            raise ValueError("Registered child and original delegation identities differ.")
        if self.snapshot is not None and (
            self.snapshot.run_id,
            self.snapshot.profile,
            self.snapshot.execution_mode,
        ) != (self.header.run_id, self.header.profile, self.header.execution_mode):
            raise ValueError("Run snapshot and accepted registration identity differ.")

    def validate_child_spec(self, spec: RunSpec) -> None:
        """Only the trusted criteria may be added to a registered original delegation."""
        if self.delegate is None or (
            spec.goal,
            spec.profile,
            spec.inputs,
            spec.scene_id,
            spec.external_run_id,
            spec.idempotency_key,
        ) != (
            self.delegate.goal,
            self.header.profile,
            self.delegate.inputs,
            None,
            None,
            None,
        ):
            raise ValueError("Derived RunSpec changed the original child request.")


@dataclass(frozen=True)
class RunWrite:
    """Finite prevalidated replacements for exactly one Run, with optional actual activation."""

    run_id: str
    changes: RunFactChanges = field(default_factory=RunFactChanges)
    snapshot: ExtensionSnapshot | None = None

    def __post_init__(self) -> None:
        _identity(self.run_id)


@dataclass(frozen=True)
class ComputationInput:
    """Actual input and its atomic submission identity, fixed before computation.

    Reading this committed original proves the same input submission on resume;
    current Run facts never replace its commit, version or input contents.
    """

    kind: Literal["planner", "evaluator"]
    call_id: str
    source_revision: int
    actual_input: Mapping[str, object]
    commit_id: str = field(kw_only=True)
    committed_revision: int = field(kw_only=True)

    def __post_init__(self) -> None:
        if self.kind not in {"planner", "evaluator"}:
            raise ValueError("Unsupported computation input kind.")
        _identity(self.call_id)
        _identity(self.commit_id)
        _nonnegative(self.source_revision)
        _nonnegative(self.committed_revision)
        object.__setattr__(self, "actual_input", freeze_json_mapping(self.actual_input))


@dataclass(frozen=True)
class DispatchIntent:
    """Original governed request and local dispatch identity preceding any side effect."""

    call_id: str
    action_id: str | None
    activation_id: str
    control_generation: int
    source_revision: int
    effective_request: Mapping[str, object]
    planning_revision: int | None = None
    operation_id: str | None = None
    device_id: str | None = None
    dispatch_epoch: int | None = None
    purpose: Literal["action", "guardrail_approval", "stop_verification", "effect_verification"] = (
        "action"
    )

    def __post_init__(self) -> None:
        for value in (self.call_id, self.activation_id):
            _identity(value)
        if self.purpose not in {
            "action",
            "guardrail_approval",
            "stop_verification",
            "effect_verification",
        }:
            raise ValueError("Unknown dispatch purpose.")
        if self.action_id is not None:
            _identity(self.action_id)
        elif self.purpose == "action":
            raise ValueError("Business dispatch requires its original Action identity.")
        _nonnegative(self.control_generation)
        _nonnegative(self.source_revision)
        if self.planning_revision is not None:
            _nonnegative(self.planning_revision)
        if (self.device_id is None) != (self.dispatch_epoch is None):
            raise ValueError("Device identity and dispatch epoch must be paired.")
        if self.dispatch_epoch is not None:
            _positive(self.dispatch_epoch)
        object.__setattr__(self, "effective_request", freeze_json_mapping(self.effective_request))


OriginalPayload: TypeAlias = (
    ComputationInput
    | DispatchIntent
    | ExecutionRecord
    | ProposalRecord
    | OperationRecord
    | RunAssessment
    | RunResult
    | RuntimeExtensionSnapshot
    | ExtensionSnapshot
    | RunRegistration
    | RunSpec
    | DecisionGroup
    | RuntimeRegistration
    | AnomalyReport
    | RootRunRegistration
    | ChildRunRegistration
    | RunRegistrationResult
    | ChildRunRegistrationResult
    | RuntimeRegistrationResult
)


@dataclass(frozen=True)
class OriginalRef:
    """Address exactly one immutable original version within its Runtime namespace."""

    record_id: str
    version: int
    run_id: str | None = None

    def __post_init__(self) -> None:
        _identity(self.record_id)
        _positive(self.version)
        if self.run_id is not None:
            _identity(self.run_id)


@dataclass(frozen=True)
class OriginalRecord:
    """Immutable content and recipients, with a budget before persistent acceptance.

    An unadopted in-memory draft or an original without receivers may omit its
    budget. Storage rejects addressed originals without a complete birth budget.
    For background Run feedback the interval bounds each call, and attempt_limit
    caps the persisted retry backoff step. Dependency waits do not consume either.
    Runtime and root admission retain finite deadlines and attempt limits.
    """

    reference: OriginalRef
    payload: OriginalPayload
    receivers: tuple[str, ...] = ()
    started_at: str | None = field(default=None, kw_only=True)
    deadline_at: str | None = field(default=None, kw_only=True)
    attempt_limit: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _unique_ids(self.receivers)
        if type(self.payload) not in get_args(OriginalPayload):
            raise TypeError("Original content must be one of the declared storage contract values.")
        _handoff_budget(self)


HandoffStatus = Literal["pending", "unknown", "accepted", "durable", "confirmed", "rejected"]
TerminalReason = Literal["receiver_rejected", "budget_exhausted"]


@dataclass(frozen=True)
class HandoffUpdate:
    """CAS of one receiver's progress; never acknowledges another original version."""

    reference: OriginalRef
    receiver_id: str
    expected_revision: int
    status: HandoffStatus
    attempts: int = 0
    deadline_at: str = field(kw_only=True)
    error: StructuredError | None = None
    attempt_limit: int = field(kw_only=True)
    started_at: str = field(kw_only=True)
    terminal_reason: TerminalReason | None = None
    terminal_at: str | None = None

    def __post_init__(self) -> None:
        _handoff_budget(self)
        _identity(self.receiver_id)
        _nonnegative(self.expected_revision)
        _nonnegative(self.attempts)
        _positive(self.attempt_limit)
        if self.attempts > self.attempt_limit:
            raise ValueError("Handoff attempts exceed the original finite limit.")
        if self.status not in {
            "pending",
            "unknown",
            "accepted",
            "durable",
            "confirmed",
            "rejected",
        }:
            raise ValueError("Unknown handoff status.")
        if self.error is not None and not isinstance(self.error, StructuredError):
            raise TypeError("Handoff error must be StructuredError.")
        if self.error is not None:
            object.__setattr__(
                self, "error", replace(self.error, details=freeze_json_mapping(self.error.details))
            )
        if self.status in {"durable", "confirmed"} and self.error is not None:
            raise ValueError("Transferred handoff cannot retain an error.")
        if self.terminal_reason is not None:
            if self.terminal_reason not in get_args(TerminalReason):
                raise ValueError("Unknown handoff terminal reason.")
            if self.terminal_at is None:
                raise ValueError("A terminal handoff requires its closure time.")
            object.__setattr__(
                self, "terminal_at", normalize_iso(self.terminal_at, "handoff.terminal_at")
            )
        elif self.terminal_at is not None:
            raise ValueError("Handoff closure time requires a terminal reason.")
        if self.terminal_reason == "receiver_rejected" and self.status != "rejected":
            raise ValueError("A receiver rejection is a rejected handoff.")
        if self.terminal_reason == "budget_exhausted" and self.status in {"durable", "confirmed"}:
            raise ValueError("A transferred handoff cannot be budget-exhausted.")


@dataclass(frozen=True)
class HandoffProgress:
    """Current progress referencing immutable content; revision is independent of Run facts.

    ``sequence`` is the original's stable order within its Run shard, ``acked_seq``
    is the shard's durable watermark at read time and ``terminal_reason`` marks a
    record that will never be delivered (the watermark may pass it).
    """

    reference: OriginalRef
    receiver_id: str
    revision: int
    status: HandoffStatus
    attempts: int = 0
    deadline_at: str = field(kw_only=True)
    error: StructuredError | None = None
    attempt_limit: int = field(kw_only=True)
    started_at: str = field(kw_only=True)
    sequence: int = 0
    terminal_reason: TerminalReason | None = None
    terminal_at: str | None = None
    acked_seq: int = 0

    def __post_init__(self) -> None:
        _handoff_budget(self)
        _nonnegative(self.sequence)
        _nonnegative(self.acked_seq)
        if self.terminal_reason is not None:
            if self.terminal_reason not in get_args(TerminalReason):
                raise ValueError("Unknown handoff terminal reason.")
            if self.terminal_at is None:
                raise ValueError("A terminal handoff requires its closure time.")
            object.__setattr__(
                self, "terminal_at", normalize_iso(self.terminal_at, "handoff.terminal_at")
            )
        elif self.terminal_at is not None:
            raise ValueError("Handoff closure time requires a terminal reason.")

    @property
    def acked(self) -> bool:
        """Report whether the shard watermark has already passed this exact original."""
        return self.sequence > 0 and self.sequence <= self.acked_seq


@dataclass(frozen=True)
class HandoffAck:
    """Advance one receiver shard's monotonic watermark over a closed contiguous prefix."""

    run_id: str | None
    receiver_id: str
    acked_seq: int
    references: tuple[OriginalRef, ...] = ()

    def __post_init__(self) -> None:
        if self.run_id is not None:
            _identity(self.run_id)
        _identity(self.receiver_id)
        _positive(self.acked_seq)
        if type(self.references) is not tuple or any(
            not isinstance(item, OriginalRef) for item in self.references
        ):
            raise TypeError("HandoffAck references must retain typed immutable OriginalRef values.")
        if len(set(self.references)) != len(self.references):
            raise ValueError("HandoffAck references must be unique.")
        if any(item.run_id != self.run_id for item in self.references):
            raise ValueError("HandoffAck reference belongs to another Run scope.")


@dataclass(frozen=True)
class HandoffWatermark:
    """Resulting durable watermark for one receiver shard."""

    run_id: str | None
    receiver_id: str
    acked_seq: int

    def __post_init__(self) -> None:
        if self.run_id is not None:
            _identity(self.run_id)
        _identity(self.receiver_id)
        _nonnegative(self.acked_seq)


@dataclass(frozen=True)
class StorageCommit:
    """One immutable finite transaction; reuse an ID only with identical content.

    expected_revisions covers the owning Run and any Runtime facts directly
    changed. Runtime revision uses run_id=None.
    Handoff CAS is separate; an ACK does not advance a Run or planning revision.
    An ACK-only transaction may omit expected_revisions; each exact handoff
    still requires its own expected revision and original receiver identity.
    """

    commit_id: str
    scope: StorageScope
    expected_revisions: tuple[ExpectedRevision, ...]
    runtime_facts: RuntimeFacts | None = None
    registrations: tuple[RunRegistration, ...] = ()
    run_writes: tuple[RunWrite, ...] = ()
    originals: tuple[OriginalRecord, ...] = ()
    handoffs: tuple[HandoffUpdate, ...] = ()
    handoff_acks: tuple[HandoffAck, ...] = ()
    bindings: tuple[RunBinding, ...] = ()
    outbox: tuple[RunOutboxMessage, ...] = ()
    inbox_update: RunInboxUpdate | None = None
    outbox_updates: tuple[RunOutboxUpdate, ...] = ()

    def __post_init__(self) -> None:
        _identity(self.commit_id)
        for name in (
            "expected_revisions",
            "registrations",
            "run_writes",
            "originals",
            "handoffs",
            "handoff_acks",
            "bindings",
            "outbox",
            "outbox_updates",
        ):
            if type(getattr(self, name)) is not tuple:
                raise TypeError("Storage commit collections must be immutable tuples.")
        keys = tuple(item.run_id for item in self.expected_revisions)
        if (not keys and not self.handoff_only) or len(keys) > 8 or len(set(keys)) != len(keys):
            raise ValueError("Fact commits require one to eight unique expected scopes.")
        if self.scope.run_id is not None:
            if keys and self.scope.run_id not in keys:
                raise ValueError("Commit scope must be in its expected revisions.")
            if not keys and (
                any(item.reference.run_id != self.scope.run_id for item in self.handoffs)
                or any(ack.run_id != self.scope.run_id for ack in self.handoff_acks)
            ):
                raise ValueError("Handoff belongs to another Run scope.")
        if (
            len(
                {item.reference.run_id for item in self.handoffs}
                | {ack.run_id for ack in self.handoff_acks}
            )
            > 8
        ):
            raise ValueError("Handoff commit exceeds the bounded scope limit.")
        if any(item.run_id != self.scope.run_id for item in self.handoff_acks):
            raise ValueError("Handoff watermark belongs to another Run scope.")
        if len({(item.run_id, item.receiver_id) for item in self.handoff_acks}) != len(
            self.handoff_acks
        ):
            raise ValueError("Handoff watermark shard must be unique per commit.")
        if self.inbox_update is not None:
            self.inbox_update.recipient(self.scope.runtime_instance_id, self.scope.run_id)
        if len({item.seq for item in self.outbox_updates}) != len(self.outbox_updates):
            raise ValueError("Outbox disposition sequence must be unique.")

    @property
    def handoff_only(self) -> bool:
        """Identify acknowledgments that delivery-only storage may submit."""
        return bool(self.handoffs or self.handoff_acks) and not (
            self.runtime_facts is not None
            or self.registrations
            or self.run_writes
            or self.originals
            or self.bindings
            or self.outbox
            or self.outbox_updates
            or self.inbox_update is not None
        )


@dataclass(frozen=True)
class ScopeRevision:
    """Resulting current-fact revision, separate from source and delivery versions."""

    run_id: str | None
    revision: int | None


@dataclass(frozen=True)
class StorageReceipt:
    """Original atomic outcome, including unchanged scopes and exact handoff versions."""

    commit_id: str
    content_digest: str
    revisions: tuple[ScopeRevision, ...]
    handoffs: tuple[HandoffProgress, ...]
    changed: bool
    handoff_acks: tuple[HandoffWatermark, ...] = ()


@dataclass(frozen=True)
class StorageCommitResult:
    """Unknown keeps ownership; not_committed guarantees the original cannot later apply."""

    status: Literal["committed", "conflict", "unknown", "not_committed"]
    receipt: StorageReceipt | None = None
    reason: str | None = None


@dataclass(frozen=True)
class ReadRuntime:
    """Read adopted Profile and actual Runtime snapshot without any Run history."""


@dataclass(frozen=True)
class ReadAnomaly:
    """Find one original anomaly route and its sole canonical body atomically."""

    anomaly_id: str


@dataclass(frozen=True)
class ReadRootByIdempotencyKey:
    """Read the original root registration through its atomic Runtime retry index."""

    key: str


@dataclass(frozen=True)
class ReadDeviceAnomalies:
    """Read indexed open recovery reasons from all original scopes, including retired Runs."""

    device_ids: tuple[str, ...]
    expected_revision: int | None = None


@dataclass(frozen=True)
class ReadRecoveryAnomalyOwners:
    """Read exact (run_id, fact_revision) pairs for all Runs owning non-soft recovery anomalies.

    Requires Runtime scope (scope.run_id is None). Returns tuple[tuple[str, int], ...]
    sorted by run_id. An empty tuple proves zero Run-owned recovery anomalies in this Runtime.
    """

    expected_revision: int | None = None

    def __post_init__(self) -> None:
        if self.expected_revision is not None:
            _nonnegative(self.expected_revision)


@dataclass(frozen=True)
class ReadDevicePendingOperations:
    """Read pending, unsettled, or unresolved Operations for the named devices across the Runtime.

    Requires Runtime scope (scope.run_id is None). Used when devices are fenced so recovery
    queries avoid scanning per-Run Operation indexes across unrelated settled children.
    """

    device_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _unique_ids(self.device_ids)


@dataclass(frozen=True)
class StoredAnomaly:
    """Detached lookup result; storage keeps only a route index alongside canonical facts."""

    report: AnomalyReport
    run_id: str | None
    business_feedback: bool
    fact_revision: int


@dataclass(frozen=True)
class ReadRunFacts:
    """Read a finite related set at one confirmed revision; absent keys remain explicit."""

    reads: RunReadSet = field(default_factory=RunReadSet)
    expected_revision: int | None = None


@dataclass(frozen=True)
class ReadRunRegistration:
    """Read original request/lineage and the actual Run extension snapshot."""


@dataclass(frozen=True)
class ReadOperations:
    """Page current operations through a maintained index, not historical export."""

    selection: Literal["all", "pending", "unsettled", "unresolved"] = "pending"
    after: str | None = None
    limit: int = 128
    expected_revision: int | None = None


@dataclass(frozen=True)
class ReadProposals:
    """Explicit bounded proposal history read."""

    after: str | None = None
    limit: int = 128
    expected_revision: int | None = None


@dataclass(frozen=True)
class ReadChildren:
    """Page direct children from the original atomic parent/trigger relation."""

    after: str | None = None
    limit: int = 128
    expected_revision: int | None = None


@dataclass(frozen=True)
class ReadRuns:
    """Page Runtime member identities from the atomic registration index."""

    after: str | None = None
    limit: int = 128
    expected_revision: int | None = None


@dataclass(frozen=True)
class ReadOperationDeviceIds:
    """Return exactly the requested device identities present in this Run's Operation index."""

    device_ids: tuple[str, ...]
    expected_revision: int | None = None


@dataclass(frozen=True)
class ReadGroupProposal:
    """Read a group's original proposal association even when group.iteration_id is absent."""

    group_id: str
    expected_revision: int | None = None


@dataclass(frozen=True)
class ReadOriginal:
    """Read the original content; never reconstruct it from current world or state."""

    reference: OriginalRef


@dataclass(frozen=True)
class ReadCleanupOriginal:
    """Read the latest Run cleanup original at an exact current fact revision.

    Publication order selects the original; its reference version need not equal
    the requested fact revision. Absence is not evidence of completed delivery.
    Run scope is required. A changed fact revision raises StorageError with
    code ``revision_conflict`` instead of returning a different version's proof.
    """

    expected_revision: int

    def __post_init__(self) -> None:
        _nonnegative(self.expected_revision)


@dataclass(frozen=True)
class ReadChildByTrigger:
    """Read the original child directly from its parent Action identity."""

    trigger_action_id: str

    def __post_init__(self) -> None:
        _identity(self.trigger_action_id)


@dataclass(frozen=True)
class ReadHandoff:
    """Read exact receiver progress, including already transferred originals."""

    reference: OriginalRef
    receiver_id: str

    def __post_init__(self) -> None:
        _identity(self.receiver_id)


@dataclass(frozen=True)
class ReadBinding:
    """Read one local binding by OS Run identity."""

    run_id: str


@dataclass(frozen=True)
class ExportRun:
    """Export the exact committed revision, with complete history by default.

    A bounded planning export retains recent terminal Operations and groups,
    outstanding execution and approval evidence, and the latest non-planning
    proposal without its bulky planning payloads. None requests complete history.
    """

    expected_revision: int
    recent_history_limit: int | None = None

    def __post_init__(self) -> None:
        limit = self.recent_history_limit
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("ExportRun.recent_history_limit must be a positive integer.")


StorageQuery: TypeAlias = (
    ReadRuntime
    | ReadAnomaly
    | ReadDeviceAnomalies
    | ReadRecoveryAnomalyOwners
    | ReadDevicePendingOperations
    | ReadRootByIdempotencyKey
    | ReadRunFacts
    | ReadRunRegistration
    | ReadOperations
    | ReadProposals
    | ReadChildren
    | ReadRuns
    | ReadOperationDeviceIds
    | ReadGroupProposal
    | ReadOriginal
    | ReadCleanupOriginal
    | ReadHandoff
    | ReadChildByTrigger
    | ReadBinding
    | ReadRunOutbox
    | ReadRunInbox
    | ExportRun
)


@dataclass(frozen=True)
class StoragePage:
    """Bounded current-fact page, with a cursor that must be paired with its revision."""

    items: tuple[OperationRecord | ProposalRecord | str, ...]
    revision: int
    next_cursor: str | None


StorageValue: TypeAlias = (
    HandoffProgress
    | RuntimeFacts
    | StoredAnomaly
    | RunFactSlice
    | RunRegistration
    | StoragePage
    | OriginalRecord
    | RunBinding
    | RunStateSnapshot
    | ProposalRecord
    | tuple[str, ...]
    | tuple[StoredAnomaly, ...]
    | tuple[RunOutboxEntry, ...]
    | tuple[RunInboxEntry, ...]
    | tuple[tuple[str, int], ...]
    | tuple[OperationRecord, ...]
    | None
)


@dataclass(frozen=True)
class StorageReadResult:
    """Isolated value plus the exact current-fact revision when present."""

    value: StorageValue
    revision: int | None


@dataclass(frozen=True)
class PendingRecordsPage:
    """Only untransferred original versions for one receiver; content is read by reference."""

    items: tuple[HandoffProgress, ...]
    next_cursor: str | None


@dataclass(frozen=True)
class HandoffReference:
    """Locate an original receiver obligation without copying its payload or mutable progress."""

    reference: OriginalRef
    receiver_id: str

    def __post_init__(self) -> None:
        _identity(self.receiver_id)


@dataclass(frozen=True)
class UnresolvedCommit:
    """Original reservation identity; absent digest denotes actual preparation still in flight."""

    scope: StorageScope
    commit_id: str
    content_digest: str | None
    kind: Literal["facts", "handoff_only"]
    handoffs: tuple[HandoffReference, ...] = ()
    storage_outcome: Literal["unknown", "not_committed"] = "unknown"
    handoff_acks: tuple[HandoffAck, ...] = ()

    def __post_init__(self) -> None:
        _identity(self.commit_id)
        if self.content_digest is not None:
            _identity(self.content_digest)
        if self.kind not in {"facts", "handoff_only"}:
            raise ValueError("Unknown original commit category.")
        if self.storage_outcome not in {"unknown", "not_committed"}:
            raise ValueError("Unresolved commit has an invalid storage outcome.")
        if type(self.handoffs) is not tuple or any(
            not isinstance(item, HandoffReference) for item in self.handoffs
        ):
            raise TypeError("Unresolved handoffs must retain typed immutable references.")
        if type(self.handoff_acks) is not tuple or any(
            not isinstance(item, HandoffAck) for item in self.handoff_acks
        ):
            raise TypeError("Unresolved handoff ACKs must retain typed immutable watermarks.")


@dataclass(frozen=True)
class UnresolvedCommitsPage:
    """Bounded stable-key discovery of reservations, without execution permission."""

    items: tuple[UnresolvedCommit, ...]
    next_cursor: str | None


@dataclass(frozen=True)
class StorageCloseResult:
    """Access closure does not settle retained obligations or transfer their responsibility.

    next_cursor belongs to unresolved commits. pending_records and its separate
    cursor are an optional receiver-filtered discovery page; empty defaults from
    a backend mean not enumerated, not proof of an empty backlog. The pending
    count keeps the backend namespace/all-receiver scope, so only the receiver
    page's own cursor proves more matching records remain. Before backend close
    or completed enumeration, a closed=False result supplies no complete counts.
    """

    closed: bool
    pending_record_count: int
    unresolved_commit_ids: tuple[str, ...] = ()
    unresolved_commits: tuple[UnresolvedCommit, ...] = ()
    unresolved_commit_count: int = 0
    next_cursor: str | None = None
    pending_records: tuple[HandoffReference, ...] = ()
    pending_next_cursor: str | None = None


class StorageError(ValueError):
    """Stable backend contract failure without vendor exception or credential text."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class StorageView(Protocol):
    """One scoped resource view; synchronous I/O must be called outside RuntimeControl."""

    def read(
        self, scope: StorageScope, query: StorageQuery, *, timeout_s: float
    ) -> StorageReadResult:
        """Return isolated content or fail on schema, scope or expected-revision mismatch."""
        ...

    def commit(self, request: StorageCommit, *, timeout_s: float) -> StorageCommitResult:
        """Atomically persist finite validated facts, originals and handoffs under expected
        revisions.
        """
        ...

    def resolve_commit(
        self, scope: StorageScope, commit_id: str, *, timeout_s: float
    ) -> StorageCommitResult:
        """Prove the original outcome; missing alone is not proof of non-application."""
        ...

    def append_run_inbox(
        self, scope: StorageScope, message: RunInboxMessage, *, timeout_s: float
    ) -> RunInboxEntry:
        """Append or return the identical original; conflicting identity or I/O fails."""
        ...

    def dispatch_run_outbox(
        self, target: StorageScope, seq: int, *, timeout_s: float
    ) -> RunInboxEntry | None:
        """Move a known dispatch to its target Inbox atomically with marking it delivered.

        A terminal or missing dispatch is a no-op. Read-only and delivery-only views
        cannot dispatch. This transfer does not apply or acknowledge Run business input.
        """
        ...

    def list_pending_records(
        self,
        scope: StorageScope,
        receiver_id: str,
        *,
        after: str | None = None,
        limit: int = 128,
        timeout_s: float,
    ) -> PendingRecordsPage:
        """Page original-version obligations without changing execution or delivery state.

        Runtime-owned originals precede Run scopes; each scope retains insertion
        order. A scoped first page therefore proves its earliest pending original.
        Cursors are opaque and must only be returned to this same query.
        """
        ...

    def list_unresolved_commits(
        self, scope: StorageScope, *, after: str | None = None, limit: int = 128, timeout_s: float
    ) -> UnresolvedCommitsPage:
        """Discover original reservations; delivery cannot seal execution-fact commits.

        Runtime-owned entries precede Run scopes. Stable scope/commit ordering and
        opaque cursors support bounded discovery without copying the whole ledger.
        """
        ...

    def release_access(self, *, timeout_s: float) -> bool:
        """Seal this access and return whether its users exited. No obligation scan."""
        ...

    def close(self, *, timeout_s: float) -> StorageCloseResult:
        """Close this view; retain unresolved memory obligations with the provider owner."""
        ...


class StorageProvider(Protocol):
    """Open storage access independently of executing Runtime or device construction."""

    def open(
        self,
        namespace: StorageNamespace,
        *,
        create: bool = False,
        mode: StorageMode = "read_write",
        timeout_s: float,
    ) -> StorageView:
        """Create explicitly or reopen exact identity/schema; recovery never grants execution."""
        ...


def storage_commit_digest(request: StorageCommit) -> str:
    """Bind all transaction content and original payload types, excluding no caller-
    controlled field.
    """
    if type(request) is not StorageCommit and (
        not is_dataclass(request) or isinstance(request, type)
    ):
        raise TypeError("to_json_dict() expects a dataclass contract instance.")
    return stable_json_hash(
        {
            "commit": request,
            "payload_types": tuple(type(item.payload).__name__ for item in request.originals),
        }
    )


def _identity(value: object) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError("Storage identity must be a nonempty plain string.")
    return value


def _positive(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("Storage version must be a positive integer.")


def _nonnegative(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Storage revision must be a nonnegative integer.")
    return value


def _unique_ids(values: tuple[str, ...]) -> None:
    if type(values) is not tuple or len(set(values)) != len(values):
        raise ValueError("Storage identities must be an immutable unique tuple.")
    for value in values:
        _identity(value)


def _handoff_budget(value: OriginalRecord | HandoffUpdate | HandoffProgress) -> None:
    values = (value.started_at, value.deadline_at, value.attempt_limit)
    if isinstance(value, OriginalRecord) and all(item is None for item in values):
        return
    if any(item is None for item in values):
        raise ValueError("Original handoff requires its complete birth budget.")
    assert value.started_at is not None and value.deadline_at is not None
    assert value.attempt_limit is not None
    start = normalize_iso(value.started_at, "handoff.started_at")
    deadline = normalize_iso(value.deadline_at, "handoff.deadline_at")
    _positive(value.attempt_limit)
    if deadline <= start:
        raise ValueError("Original handoff deadline must follow its birth.")
    object.__setattr__(value, "started_at", start)
    object.__setattr__(value, "deadline_at", deadline)
