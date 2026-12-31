"""Finite, exact-version recovery evidence assembled from canonical provider indexes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from lagrange_os.common.deadline import Deadline
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.harness.session.facts import RunFactSlice, RunReadSet
from lagrange_os.harness.session.state_port import RunEvidencePending
from lagrange_os.runtime.anomalies.routes import (
    affected_branch_run_ids,
    affected_operation_bindings,
)
from lagrange_os.runtime.runs.state._recovery_reads import tree_anomaly_owners
from lagrange_os.runtime.storage import (
    ReadDeviceAnomalies,
    ReadOperations,
    ReadRunRegistration,
    ReadRuntime,
    RunRegistration,
    RuntimeFacts,
    StoragePage,
    StoredAnomaly,
)

if TYPE_CHECKING:
    from lagrange_os.runtime.control import DeviceLease
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


@dataclass(frozen=True)
class RecoveryEvidence:
    """Detached finite evidence and a whole-tree revision vector, never stored as an aggregate."""

    root_run_id: str
    generation: int
    facts: tuple[RunFactSlice, ...]
    records: tuple[OperationRecord, ...]
    device_anomalies: tuple[AnomalyReport, ...] = ()
    runtime_revision: int = 0
    fenced_leases: tuple[DeviceLease, ...] = ()
    settled_revisions: tuple[tuple[str, int], ...] = ()
    retired_run_ids: frozenset[str] = frozenset()

    @property
    def source_revisions(self) -> tuple[tuple[str, int], ...]:
        """Return the exact live Run revisions represented by these detached fact slices."""
        return (
            *tuple(
                (item.header.run_id, item.revision)
                for item in self.facts
                if item.header.run_id not in self.retired_run_ids
            ),
            *self.settled_revisions,
        )

    @property
    def retired_revisions(self) -> tuple[tuple[str, int], ...]:
        """Keep retired evidence in physical proofs after its live owner has exited."""
        return tuple(
            (item.header.run_id, item.revision)
            for item in self.facts
            if item.header.run_id in self.retired_run_ids
        )

    @property
    def anomalies(self) -> tuple[AnomalyReport, ...]:
        """Merge this evidence's Run and device reports by original anomaly identity."""
        reports = {
            report.anomaly_id: report
            for item in self.facts
            for report in item.header.recovery_anomalies
        }
        reports.update((report.anomaly_id, report) for report in self.device_anomalies)
        return tuple(reports.values())


def owning_root_run_id(runtime: AgentRuntime, run_id: str) -> str | None:
    """Resolve the root from local Control, returning None for an unknown Run."""
    local = runtime._control.find_snapshot(run_id)
    return local.root_run_id if local is not None else None


@dataclass
class _ScopeCollector:
    runtime: AgentRuntime
    members: dict[str, str | None]
    retired_ids: set[str]
    loaded: dict[str, RunFactSlice]
    queue: list[str]
    queued: set[str]
    deadline: Deadline


def _enqueue_member(collector: _ScopeCollector, run_id: str) -> None:
    if run_id not in collector.loaded and run_id not in collector.queued:
        collector.queued.add(run_id)
        collector.queue.append(run_id)


def _add_with_ancestors(collector: _ScopeCollector, target_id: str) -> None:
    chain: list[str] = []
    visited: set[str] = set()
    current: str | None = target_id
    while current is not None and current not in visited:
        visited.add(current)
        if current in collector.members:
            # The first missing child can be visible in storage before its parent
            # adopts it, or join Control after the membership snapshot.
            control = collector.runtime._control
            if chain and (
                control.spawns.pending_registration(current, chain[-1]) is not None
                or control.find_snapshot(chain[-1]) is not None
            ):
                raise RunEvidencePending("Recovery membership changed during child registration.")
            collector.retired_ids.update(chain)
            break
        reg = collector.runtime._state_port._read_owned(
            current, ReadRunRegistration(), deadline=collector.deadline
        ).value
        if not isinstance(reg, RunRegistration):
            return
        chain.append(current)
        current = reg.header.parent_run_id
    else:
        return
    for node in chain:
        _enqueue_member(collector, node)
    while current is not None and current in collector.members:
        _enqueue_member(collector, current)
        current = collector.members[current]


def _initial_required_members(
    runtime: AgentRuntime,
    root_run_id: str,
    fenced_leases: tuple[DeviceLease, ...],
    all_members: tuple[tuple[str, str | None, bool], ...],
    *,
    deadline: Deadline,
) -> _ScopeCollector:
    members = {run_id: parent for run_id, parent, _ in all_members}
    collector = _ScopeCollector(runtime, members, set(), {}, [], set(), deadline)
    seeds: set[str] = {root_run_id}
    seeds.update(run_id for run_id, _, settled in all_members if not settled)
    with runtime._state_port._query_use(None):
        owners = tree_anomaly_owners(runtime._state_port, root_run_id, deadline=deadline)
        for owner, _ in owners:
            seeds.add(owner)
        for lease in fenced_leases:
            if lease.fenced_operation is not None:
                seeds.add(lease.fenced_operation[0])
        for seed in seeds:
            _add_with_ancestors(collector, seed)
    return collector


def _load_member_evidence(
    runtime: AgentRuntime,
    run_id: str,
    records: dict[tuple[str, str], OperationRecord],
    *,
    deadline: Deadline,
) -> RunFactSlice:
    current = runtime._state_port.read_facts(run_id, deadline=deadline)
    related = {
        report.operation_id
        for report in current.header.recovery_anomalies
        if report.run_id == run_id and report.operation_id is not None
    }
    related.update(item.operation_id for item in current.header.recovery_verifications)
    related.update(item.operation_id for item in current.header.guardrail_review_escalations)
    for selection in ("pending", "unsettled", "unresolved"):
        query = ReadOperations(selection, expected_revision=current.revision)
        while True:
            page = runtime._state_port._read(run_id, query, deadline=deadline).value
            if not isinstance(page, StoragePage):
                raise TypeError("Storage returned invalid recovery Operation membership.")
            for record in page.items:
                if not isinstance(record, OperationRecord):
                    raise TypeError("Recovery Operation index returned another fact kind.")
                records[(run_id, record.ref.operation_id)] = record
            if page.next_cursor is None:
                break
            query = ReadOperations(selection, page.next_cursor, expected_revision=current.revision)
    missing_related = tuple(op_id for op_id in related if (run_id, op_id) not in records)
    if missing_related:
        current = runtime._state_port.read_facts(
            run_id,
            RunReadSet(operation_ids=missing_related),
            expected_revision=current.revision,
            deadline=deadline,
        )
        for operation in current.operations.values():
            if operation is not None:
                records[(run_id, operation.ref.operation_id)] = operation
    if related:
        merged_ops = dict(current.operations)
        for op_id in related:
            if op_id not in merged_ops:
                merged_ops[op_id] = records.get((run_id, op_id))
        current = replace(current, operations=merged_ops)
    return current


def _collect_referenced_members(
    fact: RunFactSlice, records: dict[tuple[str, str], OperationRecord]
) -> set[str]:
    referenced = set(affected_branch_run_ids((fact,)))
    referenced.update(run_id for run_id, _, _, _ in affected_operation_bindings((fact,)))
    referenced.update(item.target.run_id for item in fact.header.recovery_verifications)
    for (owner_id, _), record in records.items():
        if owner_id == fact.header.run_id and record.ref.kind == "delegation":
            referenced.add(record.ref.target_id)
    return referenced


def _read_referenced_operations(
    runtime: AgentRuntime,
    by_run: dict[str, RunFactSlice],
    records: dict[tuple[str, str], OperationRecord],
    fenced_leases: tuple[DeviceLease, ...],
    *,
    deadline: Deadline,
) -> None:
    facts = tuple(by_run.values())
    bindings = affected_operation_bindings(facts)
    missing_by_run: dict[str, dict[str, None]] = {}
    # Resolved effects leave the unsettled index before their isolation is released.
    for lease in fenced_leases:
        if lease.fenced_operation is not None and lease.fenced_operation not in records:
            owner, operation_id = lease.fenced_operation
            missing_by_run.setdefault(owner, {})[operation_id] = None
    for run_id, operation_id, _, _ in bindings:
        if run_id not in by_run:
            raise ValueError("Original anomaly execution is outside its root tree.")
        if (run_id, operation_id) not in records:
            missing_by_run.setdefault(run_id, {})[operation_id] = None
    verifications = tuple(
        verification for item in facts for verification in item.header.recovery_verifications
    )
    for verification in verifications:
        target = verification.target
        if target.run_id not in by_run:
            raise ValueError("Verification target is outside its original root tree.")
        if (target.run_id, target.operation_id) not in records:
            missing_by_run.setdefault(target.run_id, {})[target.operation_id] = None
    for run_id, op_ids in missing_by_run.items():
        loaded = runtime._state_port.read_facts(
            run_id,
            RunReadSet(operation_ids=tuple(op_ids)),
            expected_revision=by_run[run_id].revision,
            deadline=deadline,
        )
        for operation_id, original in loaded.operations.items():
            if original is not None:
                records[(run_id, operation_id)] = original
    for run_id, operation_id, device_id, epoch in bindings:
        original = records.get((run_id, operation_id))
        if original is None or (original.ref.device_id, original.ref.dispatch_epoch) != (
            device_id,
            epoch,
        ):
            raise ValueError("Original anomaly execution no longer matches its canonical identity.")


def _read_settled_revisions(
    runtime: AgentRuntime, run_ids: tuple[str, ...], *, deadline: Deadline
) -> tuple[tuple[str, int], ...]:
    if not run_ids:
        return ()
    settled: list[tuple[str, int]] = []
    with runtime._state_port._query_use(None):
        for key in run_ids:
            original = runtime._state_port._read_owned(
                key, ReadRunRegistration(), deadline=deadline
            )
            if not isinstance(original.value, RunRegistration) or original.revision is None:
                raise RunEvidencePending("A settled child has no confirmed original registration.")
            settled.append((key, original.revision))
    return tuple(settled)


def read_recovery_evidence(runtime: AgentRuntime, root_run_id: str) -> RecoveryEvidence:
    """Read only unresolved memberships and explicitly associated original executions."""
    deadline = Deadline(runtime._state_port._call_timeout_s)
    root = runtime._control.find_snapshot(root_run_id)
    if root is None:
        raise RunEvidencePending("Recovery root retired before evidence collection.")
    fenced_leases = tuple(
        lease
        for device_id in root.fenced_device_ids
        if (lease := runtime._control.devices.device_snapshot(device_id)) is not None
        and lease.fenced
        and lease.run_id == root_run_id
        and lease.generation == root.generation
    )
    runtime_read = runtime._state_port._read(None, ReadRuntime(), deadline=deadline)
    if not isinstance(runtime_read.value, RuntimeFacts) or runtime_read.revision is None:
        raise ValueError("Recovery requires confirmed Runtime facts.")
    all_members = runtime._control.tree_members(root_run_id)
    if not all_members:
        raise RunEvidencePending("Recovery root retired during evidence collection.")
    collector = _initial_required_members(
        runtime, root_run_id, fenced_leases, all_members, deadline=deadline
    )
    by_run = collector.loaded
    records: dict[tuple[str, str], OperationRecord] = {}
    while collector.queue:
        run_id = collector.queue.pop(0)
        fact = _load_member_evidence(runtime, run_id, records, deadline=deadline)
        by_run[run_id] = fact
        referenced = _collect_referenced_members(fact, records)
        if referenced:
            with runtime._state_port._query_use(None):
                for ref_id in referenced:
                    _add_with_ancestors(collector, ref_id)
    _read_referenced_operations(runtime, by_run, records, fenced_leases, deadline=deadline)
    settled_revisions = _read_settled_revisions(
        runtime, tuple(sorted(collector.members.keys() - by_run.keys())), deadline=deadline
    )
    devices = set(root.fenced_device_ids)
    devices.update(
        record.ref.device_id for record in records.values() if record.ref.device_id is not None
    )
    reasons = runtime._state_port._read(
        None, ReadDeviceAnomalies(tuple(sorted(devices)), runtime_read.revision), deadline=deadline
    )
    if not isinstance(reasons.value, tuple) or not all(
        isinstance(item, StoredAnomaly) for item in reasons.value
    ):
        raise TypeError("Storage returned invalid original device anomaly reasons.")
    reports = tuple(
        item.report
        for item in reasons.value
        if isinstance(item, StoredAnomaly)
        and (
            item.run_id in collector.members
            or item.run_id in collector.retired_ids
            or item.run_id is None
            and item.report.operation_id is None
            and item.report.action_id is None
        )
    )
    return RecoveryEvidence(
        root_run_id,
        root.generation,
        tuple(by_run.values()),
        tuple(records.values()),
        reports,
        runtime_read.revision,
        fenced_leases,
        tuple(settled_revisions),
        frozenset(collector.retired_ids),
    )
