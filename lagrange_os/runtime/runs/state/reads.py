"""Targeted provider queries; no Runtime-owned fact tables or retained ancestry mirror."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, overload

from lagrange_os.common.deadline import Deadline
from lagrange_os.harness.loop.plan import RunPlan
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import OperationRecord, OperationRef
from lagrange_os.harness.recovery.contracts import RecoveryContext
from lagrange_os.harness.session.decision_groups import DecisionGroup
from lagrange_os.harness.session.execution_budget import effective_execution_deadline
from lagrange_os.harness.session.facts import (
    RunFactSlice,
    RunHeader,
    RunReadSet,
)
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunResult, RunSpec
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.session.state_port import (
    RunControlSnapshot,
    RunRevisionConflict,
    RunStateSnapshot,
)
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control import ControlSnapshot, RuntimeControl
from lagrange_os.runtime.runs.state._read_cache import (
    ImmutableValueCache,
    ProgressionReadCache,
    control_cache_key,
    facts_cover_reads,
    merge_fact_slices,
    missing_reads,
    with_has_recovery,
)
from lagrange_os.runtime.runs.state._recovery_reads import read_recovery_context
from lagrange_os.runtime.runs.state.capture import (
    StateCapture,
    with_recovery_context,
)
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    pass


class RunStateQueries:
    """Read explicit storage projections without issuing execution permission."""

    def __init__(
        self,
        view: storage.StorageView,
        runtime_instance_id: str,
        control: RuntimeControl,
        storage_resource_id: str,
        *,
        on_cleanup_ready: Callable[[str], None] | None = None,
        call_timeout_s: float = 30.0,
        diagnostics: RuntimeDiagnostics | None = None,
    ) -> None:
        self._diagnostics = diagnostics
        self._storage = view
        self._runtime_instance_id = runtime_instance_id
        self._control = control
        self._storage_resource_id = storage_resource_id
        self._on_cleanup_ready = on_cleanup_ready
        Deadline(call_timeout_s)
        self._call_timeout_s = call_timeout_s
        self._registration_cache: ImmutableValueCache[storage.RunRegistration] = (
            ImmutableValueCache()
        )
        self._spec_cache: ImmutableValueCache[RunSpec] = ImmutableValueCache()
        self._progression_cache = ProgressionReadCache()

    def _lane_idle_stamp(self, run_id: str) -> int | None:
        return None

    def _scope(self, run_id: str | None) -> storage.StorageScope:
        return storage.StorageScope(self._runtime_instance_id, run_id)

    @contextmanager
    def _query_use(self, run_id: str | None) -> Iterator[None]:
        use = self._control.acquire_query_resource(self._storage_resource_id, run_id=run_id)
        try:
            yield
        finally:
            ready = self._control.release_query_resource(use)
            if ready is not None and self._on_cleanup_ready is not None:
                self._on_cleanup_ready(ready)

    def _read(
        self, run_id: str | None, query: storage.StorageQuery, *, deadline: Deadline | None = None
    ) -> storage.StorageReadResult:
        with self._query_use(run_id):
            return self._read_owned(run_id, query, deadline=deadline)

    def _read_owned(
        self, run_id: str | None, query: storage.StorageQuery, *, deadline: Deadline | None = None
    ) -> storage.StorageReadResult:
        deadline = deadline or Deadline(self._call_timeout_s)
        try:
            return self._storage.read(self._scope(run_id), query, timeout_s=deadline.remaining())
        except storage.StorageError as exc:
            if exc.code != "revision_conflict" or run_id is None:
                raise
            expected = getattr(query, "expected_revision", None)
            if expected is None:
                raise
            current = self._read_owned(run_id, storage.ReadRunFacts(), deadline=deadline)
            if current.revision is None:
                raise KeyError(run_id) from exc
            raise RunRevisionConflict(run_id, expected, current.revision) from exc

    def read_facts(
        self,
        run_id: str,
        reads: RunReadSet = RunReadSet(),
        *,
        expected_revision: int | None = None,
        deadline: Deadline | None = None,
        allow_unactivated: bool = False,
    ) -> RunFactSlice:
        """Read a finite set of facts and overlay local recovery containment.

        Handle lookup can also inspect a committed registration awaiting activation.
        """
        if not allow_unactivated and self._progression_cache.active_for(run_id):
            return self._read_facts_scoped(
                run_id, reads, expected_revision=expected_revision, deadline=deadline
            )
        return self._read_facts_uncached(
            run_id,
            reads,
            expected_revision=expected_revision,
            deadline=deadline,
            allow_unactivated=allow_unactivated,
        )

    def _control_cache_key(
        self, run_id: str
    ) -> tuple[int, bool, bool, bool, bool, bool, bool] | None:
        local = self._control.find_snapshot(run_id)
        if local is None:
            return None
        diagnostic = self._control.is_diagnostic_run(run_id) and self._control.execution_permitted(
            run_id
        )
        return control_cache_key(local, diagnostic_execution=diagnostic)

    def _read_facts_scoped(
        self,
        run_id: str,
        reads: RunReadSet,
        *,
        expected_revision: int | None,
        deadline: Deadline | None,
    ) -> RunFactSlice:
        stamp = self._lane_idle_stamp(run_id)
        control_key = self._control_cache_key(run_id)
        if stamp is None or control_key is None:
            self._progression_cache.invalidate(run_id)
            return self._read_facts_uncached(
                run_id, reads, expected_revision=expected_revision, deadline=deadline
            )
        cached = self._progression_cache.get(run_id, stamp, control_key)
        if cached is not None and (
            expected_revision is None or cached.revision == expected_revision
        ):
            if facts_cover_reads(cached, reads):
                return cached
            merged = self._fill_missing_scoped(
                run_id, cached, reads, stamp, expected_revision=expected_revision, deadline=deadline
            )
            if merged is not None:
                return merged
        facts = self._read_facts_uncached(
            run_id, reads, expected_revision=expected_revision, deadline=deadline
        )
        if self._lane_idle_stamp(run_id) == stamp:
            self._progression_cache.put(run_id, facts, stamp, self._control_cache_key(run_id))
        else:
            self._progression_cache.invalidate(run_id)
        return facts

    def _fill_missing_scoped(
        self,
        run_id: str,
        cached: RunFactSlice,
        reads: RunReadSet,
        stamp: int,
        *,
        expected_revision: int | None,
        deadline: Deadline | None,
    ) -> RunFactSlice | None:
        missing = missing_reads(cached, reads)
        try:
            extra = self._read_facts_uncached(
                run_id, missing, expected_revision=cached.revision, deadline=deadline
            )
        except RunRevisionConflict:
            self._progression_cache.invalidate(run_id)
            if expected_revision is not None:
                raise
            return None
        merged = merge_fact_slices(cached, extra)
        if self._lane_idle_stamp(run_id) == stamp:
            self._progression_cache.put(run_id, merged, stamp, self._control_cache_key(run_id))
        else:
            self._progression_cache.invalidate(run_id)
        return merged

    def _read_facts_uncached(
        self,
        run_id: str,
        reads: RunReadSet = RunReadSet(),
        *,
        expected_revision: int | None = None,
        deadline: Deadline | None = None,
        allow_unactivated: bool = False,
    ) -> RunFactSlice:
        with self._query_use(run_id):
            result = self._read_owned(
                run_id, storage.ReadRunFacts(reads, expected_revision), deadline=deadline
            )
            facts, local = self._checked_facts(run_id, result)
            if local is None and not (
                allow_unactivated
                and facts.header.status == "created"
                and facts.control.extension_snapshot_id is None
            ):
                _require_completed_history(facts.header.status, facts.header.metadata)
            has_recovery = local.recovery_blocked if local is not None else False
            diagnostic = (
                local is not None
                and self._control.is_diagnostic_run(run_id)
                and self._control.execution_permitted(run_id)
            )
            return with_has_recovery(facts, has_recovery, diagnostic_execution=diagnostic)

    def _checked_facts(
        self, run_id: str, result: storage.StorageReadResult
    ) -> tuple[RunFactSlice, ControlSnapshot | None]:
        if result.value is None:
            raise KeyError(run_id)
        if not isinstance(result.value, RunFactSlice):
            raise TypeError("Storage returned a non-fact Run read.")
        if result.value.header.run_id != run_id or result.revision != result.value.revision:
            raise storage.StorageError("invalid_storage", "Run and MVCC receipt revisions differ.")
        return result.value, self._control.find_snapshot(run_id)

    @overload
    def _read_named_fact(
        self, run_id: str, kind: Literal["operation"], identity: str
    ) -> OperationRecord | None: ...

    @overload
    def _read_named_fact(
        self, run_id: str, kind: Literal["group"], identity: str
    ) -> DecisionGroup | None: ...

    def _read_named_fact(
        self, run_id: str, kind: Literal["operation", "group"], identity: str
    ) -> OperationRecord | DecisionGroup | None:
        """Read the named record and its header from one storage snapshot."""
        reads = (
            RunReadSet(operation_ids=(identity,))
            if kind == "operation"
            else RunReadSet(group_ids=(identity,))
        )
        facts = self.read_facts(run_id, reads)
        return facts.operations[identity] if kind == "operation" else facts.groups[identity]

    def read_control(self, run_id: str) -> RunControlSnapshot:
        """Read bounded facts plus current recovery containment, without historical export."""
        return self.read_facts(run_id).control

    def root_budget(
        self, facts: RunHeader | RunState, *, deadline: Deadline | None = None
    ) -> tuple[float, int]:
        """Read the Root's confirmed credit for a locally owned Run."""
        if facts.parent_run_id is None:
            return facts.paused_budget_total_s, facts.budget_version
        if self._control.hooks is None or facts.base_soft_deadline_at is None:
            return 0.0, 0
        local = self._control.find_snapshot(facts.run_id)
        if local is None:
            return facts.root_paused_offset_at_start, 0
        root = self.read_facts(local.root_run_id, deadline=deadline).header
        return root.paused_budget_total_s, root.budget_version

    def find_control(self, run_id: str) -> RunControlSnapshot | None:
        """Read optional bounded facts."""
        try:
            return self.read_control(run_id)
        except KeyError as error:
            if error.args == (run_id,):
                return None
            raise

    def read_registration(
        self, run_id: str, *, deadline: Deadline | None = None
    ) -> storage.RunRegistration:
        """Read the original accepted request and lineage from its canonical provider."""
        cached = self._registration_cache.get(run_id)
        if cached is not None:
            return cached
        value = self._read(run_id, storage.ReadRunRegistration(), deadline=deadline).value
        if value is None:
            raise KeyError(run_id)
        if not isinstance(value, storage.RunRegistration):
            raise TypeError("Storage returned an invalid Run registration.")
        self._registration_cache.put(run_id, value)
        if value.spec is not None:
            self._spec_cache.put(run_id, value.spec)
        return value

    def read_run_spec(self, run_id: str, *, deadline: Deadline | None = None) -> RunSpec:
        """Use the original trusted criteria issued for this confirmed registration."""
        cached = self._spec_cache.get(run_id)
        if cached is not None:
            return cached
        registration = self.read_registration(run_id, deadline=deadline)
        if registration.spec is not None:
            self._spec_cache.put(run_id, registration.spec)
            return registration.spec
        original = self._read(
            run_id,
            storage.ReadOriginal(storage.OriginalRef("child-spec", 1, run_id)),
            deadline=deadline,
        ).value
        if not isinstance(original, storage.OriginalRecord) or not isinstance(
            original.payload, RunSpec
        ):
            raise ValueError("Child Run has no confirmed outcome criteria.")
        self._spec_cache.put(run_id, original.payload)
        return original.payload

    def find_root_by_idempotency_key(self, key: str) -> storage.RunRegistration | None:
        """Read the original registered request; Runtime decides whether replay content agrees."""
        value = self._read(None, storage.ReadRootByIdempotencyKey(key)).value
        if value is not None and not isinstance(value, storage.RunRegistration):
            raise TypeError("Storage returned invalid root retry registration.")
        return value

    def require_parent_run_id(self, run_id: str) -> str | None:
        """Read immutable lineage without maintaining an independent registry."""
        return self.read_registration(run_id).header.parent_run_id

    def parent_run_id(self, run_id: str) -> str | None:
        """Read optional lineage."""
        try:
            return self.require_parent_run_id(run_id)
        except KeyError:
            return None

    def _read_index_value(
        self, run_id: str | None, query: storage.StorageQuery, *, deadline: Deadline | None = None
    ) -> storage.StorageValue:
        """Read index items; any page revision is used only to pin this projection's next page."""
        return self._read(run_id, query, deadline=deadline).value

    def _pages(
        self,
        run_id: str | None,
        query: storage.ReadOperations
        | storage.ReadProposals
        | storage.ReadChildren
        | storage.ReadRuns,
    ) -> tuple[OperationRecord | ProposalRecord | str, ...]:
        items: list[OperationRecord | ProposalRecord | str] = []
        deadline = Deadline(self._call_timeout_s)
        while True:
            value = self._read_index_value(run_id, query, deadline=deadline)
            if not isinstance(value, storage.StoragePage):
                raise TypeError("Storage returned an invalid indexed page.")
            items.extend(value.items)
            if value.next_cursor is None:
                return tuple(items)
            if value.next_cursor == query.after:
                raise ValueError("Storage page cursor did not advance.")
            query = replace(query, after=value.next_cursor, expected_revision=value.revision)

    def run_ids(self) -> tuple[str, ...]:
        """Explicitly enumerate Runtime members through the provider's registration index."""
        return self._identities(self._pages(None, storage.ReadRuns()))

    def child_run_ids(self, run_id: str) -> tuple[str, ...]:
        """Read direct children through their atomic original lineage index."""
        return self._identities(self._pages(run_id, storage.ReadChildren()))

    @staticmethod
    def _identities(values: tuple[OperationRecord | ProposalRecord | str, ...]) -> tuple[str, ...]:
        if not all(isinstance(value, str) for value in values):
            raise TypeError("Storage identity index returned payloads.")
        return tuple(value for value in values if isinstance(value, str))

    def parents_snapshot(self) -> dict[str, str | None]:
        """Explicitly inspect lineage; this detached view is not a canonical registry."""
        return {run_id: self.require_parent_run_id(run_id) for run_id in self.run_ids()}

    def read_operation(self, run_id: str, operation_id: str) -> OperationRecord | None:
        """Read exactly one canonical Operation."""
        return self._read_named_fact(run_id, "operation", operation_id)

    def read_operations_batch(
        self, run_id: str, operation_ids: tuple[str, ...]
    ) -> dict[str, OperationRecord | None]:
        """Read a finite batch of canonical Operations from one fact slice."""
        unique = tuple(dict.fromkeys(operation_ids))
        if not unique:
            return {}
        facts = self.read_facts(run_id, RunReadSet(operation_ids=unique))
        return {operation_id: facts.operations[operation_id] for operation_id in unique}

    def read_groups_batch(
        self, run_id: str, group_ids: tuple[str, ...]
    ) -> dict[str, DecisionGroup | None]:
        """Read a finite batch of DecisionGroups from one fact slice."""
        unique = tuple(dict.fromkeys(group_ids))
        if not unique:
            return {}
        facts = self.read_facts(run_id, RunReadSet(group_ids=unique))
        return {group_id: facts.groups[group_id] for group_id in unique}

    def _operations(
        self,
        run_id: str,
        selection: Literal["all", "pending", "unsettled", "unresolved"],
        *,
        expected_revision: int | None = None,
    ) -> tuple[OperationRecord, ...]:
        values = self._pages(
            run_id, storage.ReadOperations(selection, expected_revision=expected_revision)
        )
        if not all(isinstance(value, OperationRecord) for value in values):
            raise TypeError("Storage Operation index returned other payloads.")
        return tuple(value for value in values if isinstance(value, OperationRecord))

    def read_operations(self, run_id: str) -> tuple[OperationRecord, ...]:
        """Explicitly inspect all canonical Operations."""
        return self._operations(run_id, "all")

    def read_pending_operations(
        self, run_id: str, *, expected_revision: int | None = None
    ) -> tuple[OperationRecord, ...]:
        """Read active pending responsibility without settled history."""
        return self._operations(run_id, "pending", expected_revision=expected_revision)

    def read_unsettled_operations(self, run_id: str) -> tuple[OperationRecord, ...]:
        """Read pending and unresolved physical outcome evidence via its maintained index."""
        return self._operations(run_id, "unsettled")

    def read_unresolved_operations(self, run_id: str) -> tuple[OperationRecord, ...]:
        """Read full canonical records for actual executions with open stopping responsibility."""
        return self._operations(run_id, "unresolved")

    def read_unresolved_operation_refs(self, run_id: str) -> tuple[OperationRef, ...]:
        """Read actual executions whose stopping responsibility remains open."""
        return tuple(record.ref for record in self.read_unresolved_operations(run_id))

    def filter_operation_device_ids(
        self, run_id: str, device_ids: tuple[str, ...]
    ) -> tuple[str, ...]:
        """Check only supplied device identities using the provider's membership index."""
        value = self._read_index_value(run_id, storage.ReadOperationDeviceIds(device_ids))
        if not isinstance(value, tuple) or not all(isinstance(item, str) for item in value):
            raise TypeError("Storage returned an invalid Operation device index.")
        return self._identities(tuple(item for item in value if isinstance(item, str)))

    def read_group(self, run_id: str, group_id: str) -> DecisionGroup | None:
        """Read one DecisionGroup by original identity."""
        return self._read_named_fact(run_id, "group", group_id)

    def read_latest_group(self, run_id: str) -> DecisionGroup | None:
        """Read the latest group index and its exact body together."""
        facts = self.read_facts(run_id, RunReadSet(include_latest_group=True))
        return facts.groups[facts.latest_group_id] if facts.latest_group_id is not None else None

    def read_latest_group_with_proposal(
        self, run_id: str
    ) -> tuple[DecisionGroup | None, ProposalRecord | None]:
        """Read original group association at one revision, including absent iteration links."""
        facts = self.read_facts(run_id, RunReadSet(include_latest_group=True))
        group = facts.groups[facts.latest_group_id] if facts.latest_group_id is not None else None
        if group is None:
            return None, None
        if group.iteration_id is not None and group.iteration_id in facts.proposals:
            proposal = facts.proposals[group.iteration_id]
            if proposal is not None and proposal.group_id == group.group_id:
                return group, proposal
        value = self._read(run_id, storage.ReadGroupProposal(group.group_id, facts.revision)).value
        if value is not None and not isinstance(value, ProposalRecord):
            raise TypeError("Storage returned an invalid group proposal.")
        return group, value

    def read_proposal(self, run_id: str, iteration_id: str) -> ProposalRecord | None:
        """Read a planning-call disposition by its original identity."""
        return self.read_proposal_with_control(run_id, iteration_id)[1]

    def read_proposal_with_control(
        self, run_id: str, iteration_id: str, *, expected_revision: int | None = None
    ) -> tuple[RunControlSnapshot, ProposalRecord | None]:
        """Read the coordination watermark and the named disposition in the same fact slice."""
        facts = self.read_facts(
            run_id, RunReadSet(proposal_ids=(iteration_id,)), expected_revision=expected_revision
        )
        return facts.control, facts.proposals[iteration_id]

    def read_proposals(self, run_id: str) -> tuple[ProposalRecord, ...]:
        """Explicitly inspect proposal feedback at one consistent revision."""
        values = self._pages(run_id, storage.ReadProposals())
        if not all(isinstance(value, ProposalRecord) for value in values):
            raise TypeError("Storage proposal index returned other payloads.")
        return tuple(value for value in values if isinstance(value, ProposalRecord))

    def read_plan(self, run_id: str) -> RunPlan | None:
        """Read the current display plan."""
        return self.read_facts(run_id).header.active_plan

    def read_metadata(self, run_id: str) -> Mapping[str, object]:
        """Read current Run metadata."""
        return self.read_facts(run_id).header.metadata

    def load_result(self, run_id: str) -> RunResult | None:
        """Read the isolated current result without exporting unrelated history."""
        return self.read_facts(run_id).result

    def find_result(self, run_id: str) -> RunResult | None:
        """Read an optional result."""
        try:
            return self.load_result(run_id)
        except KeyError:
            return None

    def read_recovery(
        self, run_id: str, *, expected_revision: int | None = None
    ) -> RecoveryContext | None:
        """Project the original causes at confirmed versions via sparse storage indexes."""
        return read_recovery_context(self, run_id, expected_revision=expected_revision)

    def _export(
        self,
        run_id: str,
        revision: int,
        *,
        recent_history_limit: int | None = None,
        deadline: Deadline | None = None,
    ) -> RunStateSnapshot:
        with self._query_use(run_id):
            query = storage.ExportRun(revision, recent_history_limit=recent_history_limit)
            trace = (
                self._diagnostics.stage(
                    run_id,
                    "run.state.storage_export",
                    {"kind": "full" if recent_history_limit is None else "recent"},
                )
                if self._diagnostics is not None
                else nullcontext()
            )
            with trace as span:
                value = self._read_owned(run_id, query, deadline=deadline).value
                if span is not None and isinstance(value, RunStateSnapshot):
                    span.set_attributes(
                        {
                            "run.history.limit": recent_history_limit or 0,
                            "run.history.proposals": len(value.state.proposal_records),
                            "run.history.groups": len(value.state.decision_groups),
                            "run.history.terminal_operations": len(
                                value.state.terminal_operation_records
                            ),
                        }
                    )
            if value is None:
                raise KeyError(run_id)
            if not isinstance(value, RunStateSnapshot):
                raise TypeError("Storage returned an invalid explicit Run export.")
            local = self._control.find_snapshot(run_id)
            if local is None:
                _require_completed_history(value.state.status, value.state.metadata)
                return replace(value, state=replace(value.state, recovery_context=None))
            if value.state.status not in TERMINAL_RUN_STATUSES and self._control.hooks is not None:
                paused_total, _ = self.root_budget(value.state, deadline=deadline)
                value = replace(
                    value,
                    state=replace(
                        value.state,
                        effective_execution_deadline_at=effective_execution_deadline(
                            value.state, paused_total
                        ),
                    ),
                )
            return with_recovery_context(value, local)

    def capture(
        self,
        run_id: str,
        *,
        expected_revision: int | None = None,
        recent_history_limit: int | None = None,
    ) -> StateCapture:
        """Capture an exact provider version, optionally projecting proposals for planning."""
        deadline = Deadline(self._call_timeout_s)
        revision = (
            expected_revision
            if expected_revision is not None
            else self.read_facts(run_id, deadline=deadline).revision
        )
        return StateCapture(
            self._export(
                run_id,
                revision,
                recent_history_limit=recent_history_limit,
                deadline=deadline,
            )
        )

    def load(self, run_id: str, *, expected_revision: int | None = None) -> RunStateSnapshot:
        """Export one confirmed version, retrying an unpinned read overtaken by a write."""
        deadline = Deadline(self._call_timeout_s)
        if expected_revision is not None:
            return self._export(run_id, expected_revision, deadline=deadline)
        while True:
            facts = self.read_facts(run_id, deadline=deadline)
            try:
                return self._export(run_id, facts.revision, deadline=deadline)
            except RunRevisionConflict:
                continue

    def find_state(self, run_id: str) -> RunState | None:
        """Explicit optional export."""
        try:
            return self.load(run_id).state
        except KeyError:
            return None

    def states_snapshot(self) -> dict[str, RunState]:
        """Explicit independent per-Run exports; no cross-Run atomicity is claimed."""
        return {run_id: self.load(run_id).state for run_id in self.run_ids()}


def completed_cleanup(value: object) -> bool:
    """Check the canonical cleanup proof that authorizes report and local retirement."""
    if not isinstance(value, Mapping) or value.get("resources_settled") is not True:
        return False
    proof = value.get("execution_facts")
    return isinstance(proof, Mapping) and proof.get("children_closed") is True


def _require_completed_history(status: str, metadata: Mapping[str, object]) -> None:
    if status not in TERMINAL_RUN_STATUSES or not completed_cleanup(metadata.get("cleanup")):
        raise RuntimeContractError(
            "runtime.run.not_live",
            "Unsettled canonical facts cannot recreate local execution control.",
        )
