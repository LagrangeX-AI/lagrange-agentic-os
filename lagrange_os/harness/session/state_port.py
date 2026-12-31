"""Atomic Run facts shared by Harness and its Runtime owner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from lagrange_os.harness.loop.plan import RunPlan
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.loop.wake import WakeReservation
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
)
from lagrange_os.harness.recovery.contracts import RecoveryContext
from lagrange_os.harness.session.decision_groups import DecisionGroup
from lagrange_os.harness.session.facts import RunChanges, RunFactSlice, RunReadSet
from lagrange_os.harness.session.planning import (
    PlanningEligibility,
    planning_eligibility_from_summary,
)
from lagrange_os.harness.session.run import ExecutionMode, RunResult, RunStatus
from lagrange_os.harness.session.run_controls import RunControls
from lagrange_os.harness.session.run_state import RunState


class RunRevisionConflict(RuntimeError):
    """The requested revision no longer identifies the canonical Run facts."""

    def __init__(self, run_id: str, expected_revision: int, actual_revision: int) -> None:
        self.run_id = run_id
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        super().__init__(
            f"Run {run_id!r} revision conflict: "
            f"expected {expected_revision}, actual {actual_revision}."
        )


class RunEvidencePending(RuntimeError):
    """Original evidence remains owned; its provider action must never be replayed."""


class RunDispatchPending(RunEvidencePending):
    """This dispatch attempt yields to capacity or to the original Action evidence."""


@dataclass(frozen=True)
class RunStateSnapshot:
    """One isolated, consistent view of state, result and revision."""

    state: RunState
    result: RunResult | None
    state_revision: int


@dataclass(frozen=True)
class RunControlSnapshot:
    """Bounded control facts; payloads and canonical history require explicit reads."""

    run_id: str
    status: RunStatus
    parent_run_id: str | None
    trigger_action_id: str | None
    profile: str
    execution_mode: ExecutionMode
    iteration_index: int
    extension_snapshot_id: str | None
    controls: RunControls
    state_revision: int
    planning_input_revision: int
    planning_consumed_revision: int
    planning_non_result_revision: int
    pending_operation_count: int
    inflight_operation_count: int
    has_recovery: bool
    has_escalations: bool
    pending_approval_count: int
    approval_required_capacity: int
    proposal_count: int
    latest_proposal_rejected: bool
    wake_reservation: WakeReservation | None = None
    control_calls: int = 0
    latest_proposal_control_invalidated: bool = False
    uncalled_proposal_count: int = 0
    has_active_wait: bool = False
    loop_feedback_revision: int = 0
    confirmed_finish_iteration_id: str | None = None
    latest_signal_duplicate: bool = False
    diagnostic_execution: bool = False

    @property
    def planning_eligibility(self) -> PlanningEligibility:
        """Apply domain eligibility using only this version's bounded scalar facts."""
        return planning_eligibility_from_summary(self)


@dataclass(frozen=True)
class RunMutationResult:
    """Isolated evidence of one commit and its related authoritative Operations."""

    run_id: str
    before_revision: int
    after_revision: int
    changed: bool
    before: RunControlSnapshot
    after: RunControlSnapshot
    operation_changes: tuple[tuple[OperationRecord | None, OperationRecord], ...] = ()
    group_changes: tuple[tuple[DecisionGroup | None, DecisionGroup], ...] = ()
    proposal_changes: tuple[tuple[ProposalRecord | None, ProposalRecord], ...] = ()
    operations: Mapping[str, OperationRecord | None] = field(default_factory=dict)
    commit_id: str | None = None
    computation_input_ids: tuple[tuple[str, str], ...] = ()


class SnapshotCapture(Protocol):
    """Exact private frame; materialize only after releasing every outer lock."""

    def materialize(self) -> RunStateSnapshot:
        """Export an isolated complete DTO; retries retain the same captured revision."""
        ...


class RunStatePort(Protocol):
    """Coordinate bounded domain changes and confirmed storage commits without exposing locks."""

    def load(self, run_id: str) -> RunStateSnapshot:
        """Explicitly export the complete Run; unknown identities raise KeyError."""
        ...

    def load_result(self, run_id: str) -> RunResult | None:
        """Read only the Run's committed result; an unknown Run raises KeyError."""
        ...

    def read_control(self, run_id: str) -> RunControlSnapshot:
        """Read bounded controls without copying historical payloads."""
        ...

    def read_facts(
        self,
        run_id: str,
        reads: RunReadSet = RunReadSet(),
        *,
        expected_revision: int | None = None,
    ) -> RunFactSlice:
        """Read one finite set of Run facts at a single confirmed revision."""
        ...

    def read_operation(self, run_id: str, operation_id: str) -> OperationRecord | None:
        """Read one isolated canonical fact."""
        ...

    def read_pending_operations(self, run_id: str) -> tuple[OperationRecord, ...]:
        """Read pending records without terminal history."""
        ...

    def read_group(self, run_id: str, group_id: str) -> DecisionGroup | None:
        """Read one proposed group."""
        ...

    def read_latest_group(self, run_id: str) -> DecisionGroup | None:
        """Read the newest group."""
        ...

    def read_latest_group_with_proposal(
        self, run_id: str
    ) -> tuple[DecisionGroup | None, ProposalRecord | None]:
        """Read an isolated group/disposition pair from one current version.

        Resolve proposal group identity even when the group omits iteration_id.
        Return only the detached pair from the same confirmed storage revision.
        """
        ...

    def read_proposal(self, run_id: str, iteration_id: str) -> ProposalRecord | None:
        """Read one planning-call disposition."""
        ...

    def read_proposal_with_control(
        self, run_id: str, iteration_id: str, *, expected_revision: int | None = None
    ) -> tuple[RunControlSnapshot, ProposalRecord | None]:
        """Read control and the named disposition at one confirmed Run revision."""
        ...

    def read_proposals(self, run_id: str) -> tuple[ProposalRecord, ...]:
        """Read isolated proposal feedback without unrelated Run history."""
        ...

    def read_plan(self, run_id: str) -> RunPlan | None:
        """Read the current plan."""
        ...

    def read_recovery(
        self, run_id: str, *, expected_revision: int | None = None
    ) -> RecoveryContext | None:
        """Read finite Recovery evidence, optionally pinned to this Run's original input."""
        ...

    def read_metadata(self, run_id: str) -> Mapping[str, object]:
        """Read current metadata."""
        ...

    def capture(
        self,
        run_id: str,
        *,
        expected_revision: int | None = None,
        recent_history_limit: int | None = None,
    ) -> SnapshotCapture:
        """Capture the exact revision, optionally projecting proposals for planning."""
        ...

    def apply(
        self, run_id: str, changes: RunChanges, *, expected_revision: int | None = None
    ) -> RunMutationResult:
        """Commit finite typed intents atomically; conflicts publish no partial facts.

        A supplied revision fences prior reads. No callback executes inside the
        storage provider. Unknown commit outcomes retain the original commit identity.
        """
        ...

    def apply_and_capture(
        self,
        run_id: str,
        changes: RunChanges,
        *,
        expected_revision: int | None = None,
        recent_history_limit: int | None = None,
    ) -> tuple[RunMutationResult, SnapshotCapture]:
        """Return a confirmed mutation and an exact committed-version export handle."""
        ...

    def apply_admitted_proposal(
        self,
        run_id: str,
        changes: RunChanges,
        *,
        expected_revision: int | None = None,
        handoff: object | None = None,
        retain_handoff_on_conflict: bool = False,
    ) -> RunMutationResult:
        """Commit proposal admission, optionally coalescing a finished computation handoff."""
        ...
