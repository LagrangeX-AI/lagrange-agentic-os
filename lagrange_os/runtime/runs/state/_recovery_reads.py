"""Sparse O(K) recovery context reads backed by canonical storage anomaly indexes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.serialization import deep_copy_contract_value
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    operation_requires_settlement,
)
from lagrange_os.harness.recovery.contracts import RecoveryContext
from lagrange_os.harness.session.facts import RunFactSlice, RunReadSet
from lagrange_os.harness.session.state_port import (
    RunEvidencePending,
    RunRevisionConflict,
)
from lagrange_os.runtime.anomalies.routes import affected_operation_bindings
from lagrange_os.runtime.control import ControlSnapshot
from lagrange_os.runtime.runs.state.capture import recovery_context_from_facts
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.runs.state.reads import RunStateQueries


@dataclass(frozen=True)
class RecoveryProjection:
    """Detached exact-version recovery causes and scoped records for one root tree."""

    owners: tuple[tuple[str, int], ...]
    reports: tuple[AnomalyReport, ...]
    records: tuple[OperationRecord, ...]
    identities: tuple[tuple[str, str], ...]
    checked_revisions: Mapping[str, int]
    scope_run_id: str
    fenced_records: tuple[OperationRecord, ...]


def _cached_registration(
    port: RunStateQueries, run_id: str, *, deadline: Deadline | None = None
) -> storage.RunRegistration | None:
    cached = port._registration_cache.get(run_id)
    if cached is not None:
        return cached
    reg = port._read_owned(run_id, storage.ReadRunRegistration(), deadline=deadline).value
    if not isinstance(reg, storage.RunRegistration):
        return None
    port._registration_cache.put(run_id, reg)
    if reg.spec is not None:
        port._spec_cache.put(run_id, reg.spec)
    return reg


def _walk_canonical_live_root(
    port: RunStateQueries, run_id: str, *, deadline: Deadline | None = None
) -> str | None:
    visited: set[str] = set()
    cursor: str | None = run_id
    while cursor is not None and cursor not in visited:
        visited.add(cursor)
        local = port._control.find_snapshot(cursor)
        if local is not None:
            return local.root_run_id
        reg = _cached_registration(port, cursor, deadline=deadline)
        if reg is None:
            return None
        cursor = reg.header.parent_run_id
    return None


def find_live_root(
    port: RunStateQueries, run_id: str, *, deadline: Deadline | None = None
) -> str | None:
    """Resolve the live owning root for a Run, walking canonical lineage only if retired."""
    local = port._control.find_snapshot(run_id)
    if local is not None:
        return local.root_run_id
    if not port._control.run_ids():
        return None
    try:
        with port._query_use(None):
            return _walk_canonical_live_root(port, run_id, deadline=deadline)
    except (RuntimeError, BufferError):
        return None


def is_in_canonical_scope(
    port: RunStateQueries,
    run_id: str,
    scope_run_id: str,
    *,
    deadline: Deadline | None = None,
    cache: dict[tuple[str, str], bool] | None = None,
) -> bool:
    """Check scope membership using local control first and canonical lineage only if retired."""
    key = (run_id, scope_run_id)
    if cache is not None and key in cache:
        return cache[key]
    if port._control.is_in_scope(run_id, scope_run_id):
        if cache is not None:
            cache[key] = True
        return True
    if port._control.find_snapshot(run_id) is not None:
        if cache is not None:
            cache[key] = False
        return False
    visited: set[str] = set()
    cursor: str | None = run_id
    matched = False
    while cursor is not None and cursor not in visited:
        visited.add(cursor)
        if cursor == scope_run_id:
            matched = True
            break
        if port._control.find_snapshot(cursor) is not None:
            matched = port._control.is_in_scope(cursor, scope_run_id)
            break
        reg = _cached_registration(port, cursor, deadline=deadline)
        if reg is None:
            break
        cursor = reg.header.parent_run_id
    if cache is not None:
        cache[key] = matched
    return matched


def tree_anomaly_owners(
    port: RunStateQueries, root_id: str, *, deadline: Deadline
) -> tuple[tuple[str, int], ...]:
    """Read root-tree Runs (including retired children) that canonically own recovery anomalies."""
    result = port._read_owned(None, storage.ReadRecoveryAnomalyOwners(), deadline=deadline).value
    if not isinstance(result, tuple):
        raise TypeError("Storage returned an invalid recovery anomaly owner index.")
    owners: list[tuple[str, int]] = []
    scope_cache: dict[tuple[str, str], bool] = {}
    for item in result:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or type(item[0]) is not str
            or type(item[1]) is not int
        ):
            raise TypeError("Storage returned an invalid recovery anomaly owner entry.")
        if is_in_canonical_scope(port, item[0], root_id, deadline=deadline, cache=scope_cache):
            owners.append((item[0], item[1]))
    return tuple(owners)


def _extract_causes(
    facts: tuple[RunFactSlice, ...],
) -> tuple[
    tuple[AnomalyReport, ...],
    tuple[tuple[str, str, str | None, int | None], ...],
    tuple[tuple[str, str], ...],
]:
    reports_by_id: dict[str, AnomalyReport] = {}
    identities: dict[tuple[str, str], None] = {}
    for item in facts:
        owner = item.header.run_id
        for report in item.header.recovery_anomalies:
            reports_by_id[report.anomaly_id] = report
            if report.operation_id is not None:
                identities[(report.run_id or owner, report.operation_id)] = None
    bindings = affected_operation_bindings(facts)
    for target_run_id, operation_id, _, _ in bindings:
        identities[(target_run_id, operation_id)] = None
    return tuple(reports_by_id.values()), bindings, tuple(identities)


def _validate_binding_record(
    record: OperationRecord | None,
    expected_binding: tuple[str | None, int | None] | None,
) -> None:
    if expected_binding is None:
        return
    if record is None or (record.ref.device_id, record.ref.dispatch_epoch) != expected_binding:
        raise ValueError("Original anomaly execution no longer matches its canonical identity.")


def _read_named_operations(
    port: RunStateQueries,
    scope_run_id: str,
    owner_revisions: Mapping[str, int],
    bindings: tuple[tuple[str, str, str | None, int | None], ...],
    identities: tuple[tuple[str, str], ...],
    *,
    deadline: Deadline,
) -> tuple[dict[tuple[str, str], OperationRecord], dict[str, int]]:
    by_run: dict[str, list[str]] = {}
    for target_run_id, operation_id in identities:
        if is_in_canonical_scope(port, target_run_id, scope_run_id, deadline=deadline):
            by_run.setdefault(target_run_id, []).append(operation_id)
    binding_meta = {(run_id, op_id): (dev_id, epoch) for run_id, op_id, dev_id, epoch in bindings}
    records: dict[tuple[str, str], OperationRecord] = {}
    checked: dict[str, int] = {}
    for target_run_id, op_ids in by_run.items():
        expected = owner_revisions.get(target_run_id)
        target_facts = port.read_facts(
            target_run_id,
            RunReadSet(operation_ids=tuple(dict.fromkeys(op_ids))),
            expected_revision=expected,
            deadline=deadline,
        )
        if target_run_id not in owner_revisions:
            checked[target_run_id] = target_facts.revision
        for operation_id, record in target_facts.operations.items():
            key = (target_run_id, operation_id)
            _validate_binding_record(record, binding_meta.get(key))
            if record is not None:
                records[key] = record
    return records, checked


def _read_fenced_records(
    port: RunStateQueries,
    scope_run_id: str,
    fenced_device_ids: tuple[str, ...],
    *,
    deadline: Deadline,
) -> tuple[OperationRecord, ...]:
    if not fenced_device_ids:
        return ()
    value = port._read_owned(
        None,
        storage.ReadDevicePendingOperations(tuple(dict.fromkeys(fenced_device_ids))),
        deadline=deadline,
    ).value
    if not isinstance(value, tuple) or not all(isinstance(item, OperationRecord) for item in value):
        raise TypeError("Storage returned invalid fenced device Operation records.")
    devices = frozenset(fenced_device_ids)
    return tuple(
        record
        for record in value
        if isinstance(record, OperationRecord)
        and record.ref.device_id in devices
        and is_in_canonical_scope(port, record.ref.run_id, scope_run_id, deadline=deadline)
        and (record.ref.status == "pending" or operation_requires_settlement(record))
    )


def load_recovery_projection(
    port: RunStateQueries,
    owners: tuple[tuple[str, int], ...],
    *,
    scope_run_id: str,
    fenced_device_ids: tuple[str, ...],
    deadline: Deadline,
    preloaded_facts: Mapping[str, RunFactSlice] | None = None,
) -> RecoveryProjection:
    """Load only the K anomaly owners and scoped affected/fenced Operations under one deadline."""
    owner_revisions = dict(owners)
    owner_facts: list[RunFactSlice] = []
    for owner, rev in owners:
        existing = preloaded_facts.get(owner) if preloaded_facts is not None else None
        if existing is not None:
            if existing.revision != rev:
                raise RunRevisionConflict(owner, existing.revision, rev)
            owner_facts.append(existing)
        else:
            owner_facts.append(port.read_facts(owner, expected_revision=rev, deadline=deadline))
    reports, bindings, identities = _extract_causes(tuple(owner_facts))
    records, checked = _read_named_operations(
        port, scope_run_id, owner_revisions, bindings, identities, deadline=deadline
    )
    fenced_records = _read_fenced_records(port, scope_run_id, fenced_device_ids, deadline=deadline)
    for record in fenced_records:
        records.setdefault((record.ref.run_id, record.ref.operation_id), record)
    return RecoveryProjection(
        owners=owners,
        reports=reports,
        records=tuple(records.values()),
        identities=identities,
        checked_revisions=checked,
        scope_run_id=scope_run_id,
        fenced_records=fenced_records,
    )


def _raise_owner_conflict(
    before: tuple[tuple[str, int], ...], after: tuple[tuple[str, int], ...]
) -> None:
    before_map = dict(before)
    after_map = dict(after)
    for run_id, old_rev in before:
        new_rev = after_map.get(run_id)
        if new_rev is not None and new_rev != old_rev:
            raise RunRevisionConflict(run_id, old_rev, new_rev)
    for run_id, new_rev in after:
        if run_id not in before_map:
            raise RunRevisionConflict(run_id, 0, new_rev)
    raise RunEvidencePending("Recovery anomaly owner set changed during canonical read.")


def revalidate_projection(
    port: RunStateQueries,
    root_id: str,
    projection: RecoveryProjection,
    *,
    fenced_device_ids: tuple[str, ...],
    deadline: Deadline,
) -> None:
    """Verify sparse anomaly owners and extra binding targets did not advance during the read."""
    owners_after = tree_anomaly_owners(port, root_id, deadline=deadline)
    if owners_after != projection.owners:
        _raise_owner_conflict(projection.owners, owners_after)
    if (
        _read_fenced_records(port, projection.scope_run_id, fenced_device_ids, deadline=deadline)
        != projection.fenced_records
    ):
        raise RunEvidencePending("Fenced device Operations changed during canonical read.")
    for target_run_id, revision in projection.checked_revisions.items():
        port.read_facts(target_run_id, expected_revision=revision, deadline=deadline)


def _revalidate_local_scope(
    port: RunStateQueries,
    run_id: str,
    local: ControlSnapshot,
    *,
    expected_revision: int,
    deadline: Deadline,
) -> RunFactSlice | None:
    facts = port.read_facts(run_id, expected_revision=expected_revision, deadline=deadline)
    after = port._control.find_snapshot(run_id)
    if after is None:
        return None
    if (
        after.root_run_id,
        after.generation,
        after.recovery_blocked,
        after.fenced_device_ids,
    ) != (
        local.root_run_id,
        local.generation,
        local.recovery_blocked,
        local.fenced_device_ids,
    ):
        raise RunEvidencePending("Recovery control scope changed during canonical read.")
    return facts


def read_recovery_context(
    port: RunStateQueries, run_id: str, *, expected_revision: int | None = None
) -> RecoveryContext | None:
    """Project recovery causes at confirmed versions via sparse storage anomaly indexes."""
    deadline = Deadline(port._call_timeout_s)
    with port._query_use(run_id):
        local = port._control.find_snapshot(run_id)
        if local is None:
            port.read_facts(run_id, expected_revision=expected_revision, deadline=deadline)
            return None
        current = port.read_facts(run_id, deadline=deadline) if expected_revision is None else None
        revision = current.revision if current is not None else expected_revision
        assert revision is not None
        root_id = local.root_run_id
        owners = tree_anomaly_owners(port, root_id, deadline=deadline)
        if not owners and not local.recovery_blocked and not local.fenced_device_ids:
            revalidated = _revalidate_local_scope(
                port, run_id, local, expected_revision=revision, deadline=deadline
            )
            if revalidated is not None and revalidated.header.recovery_anomalies:
                raise RunEvidencePending(
                    "Recovery anomaly owner set changed during canonical read."
                )
            after_owners = tree_anomaly_owners(port, root_id, deadline=deadline)
            if after_owners:
                _raise_owner_conflict(owners, after_owners)
            return None
        if current is None:
            current = port.read_facts(
                run_id, expected_revision=expected_revision, deadline=deadline
            )
        projection = load_recovery_projection(
            port,
            owners,
            scope_run_id=run_id,
            fenced_device_ids=local.fenced_device_ids,
            deadline=deadline,
            preloaded_facts={run_id: current},
        )
        revalidate_projection(
            port, root_id, projection, fenced_device_ids=local.fenced_device_ids, deadline=deadline
        )
        if (
            _revalidate_local_scope(
                port,
                run_id,
                local,
                expected_revision=revision,
                deadline=deadline,
            )
            is None
        ):
            return None
        context = recovery_context_from_facts(
            run_id,
            projection.reports,
            projection.records,
            recovery_blocked=local.recovery_blocked,
            fenced_device_ids=local.fenced_device_ids,
            affected_identities=projection.identities,
        )
        return deep_copy_contract_value(context)
