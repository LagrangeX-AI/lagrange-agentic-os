"""Apply original anomalies and their Inbox disposition in one scoped write."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.ids import new_global_id
from lagrange_os.common.serialization import from_json_dict, to_json_dict
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.harness.recovery.lifecycle import anomaly_source, arbitrate_anomaly
from lagrange_os.harness.session.decision_groups import decision_action_id
from lagrange_os.harness.session.facts import (
    RecordRecoveryAnomaly,
    RecordSoftAnomaly,
    RunChanges,
    RunFactSlice,
    RunReadSet,
    SetMetadata,
)
from lagrange_os.harness.session.reporting import LifecycleRecord
from lagrange_os.runtime.anomalies.contracts import AnomalyReportResult
from lagrange_os.runtime.anomalies.index import AnomalyIngestOutcome
from lagrange_os.runtime.anomalies.location import AnomalyLocation
from lagrange_os.runtime.anomalies.reporting import contain_anomaly
from lagrange_os.runtime.runs.state._recovery_reads import find_live_root
from lagrange_os.runtime.runs.state.originals import mutation_originals
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.control import ControlSnapshot
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime
    from lagrange_os.runtime.runs.state.port import RunStatePortImpl


def _resolve_live_owner(
    runtime: AgentRuntime,
    run_id: str | None,
    local: ControlSnapshot | None,
    route: Mapping[str, object],
    deadline: Deadline,
) -> ControlSnapshot | None:
    root = local.root_run_id if local is not None else route.get("root_run_id")
    if not isinstance(root, str) and run_id is not None:
        root = find_live_root(runtime._state_port, run_id, deadline=deadline)
    return runtime._control.find_snapshot(root) if isinstance(root, str) else None


def consume_anomaly(
    runtime: AgentRuntime, entry: storage.RunInboxEntry
) -> AnomalyIngestOutcome | None:
    """Arbitrate against the canonical source after entering its writer."""
    port = runtime._state_port
    target = entry.message.target_run_id
    run_id = None if target == runtime.runtime_instance_id else target
    body, raw_route = entry.message.payload["report"], entry.message.payload["route"]
    if not isinstance(body, Mapping) or not isinstance(raw_route, Mapping):
        raise ValueError("Anomaly input requires its original report and containment route.")
    report = from_json_dict(body, AnomalyReport)
    deadline = Deadline(port._call_timeout_s)
    local = runtime._control.find_snapshot(run_id) if run_id is not None else None
    reads = (
        RunReadSet(operation_ids=(report.operation_id,)) if report.operation_id else RunReadSet()
    )
    facts = None
    if run_id is not None:
        try:
            facts = port.read_inbox_facts(run_id, reads, deadline=deadline)
        except KeyError:
            _dispose(port, entry, run_id, None, True, deadline)
            return None
    previous = port.read_anomaly(report.anomaly_id)
    status = arbitrate_anomaly(previous.report if previous is not None else None, report)
    if facts and previous and previous.run_id == run_id and previous.fact_revision > facts.revision:
        raise storage.StorageError("revision_conflict", "Anomaly source changed during its read.")
    operation = facts.operations.get(report.operation_id) if facts and report.operation_id else None
    if (
        (previous is not None and previous.run_id not in (None, run_id))
        or (report.run_id is not None and report.run_id != run_id)
        or (
            run_id is not None
            and (
                report.operation_id is not None
                and not _matches_operation(report, operation)
                or report.operation_id is None
                and report.action_id is not None
            )
        )
    ):
        status = "rejected"
    relocating = previous is not None and previous.run_id is None and run_id is not None
    adopt = status == "accepted" or status == "duplicate" and relocating
    if status == "rejected" or not adopt and facts is None:
        revision = (
            facts.revision
            if facts
            else port._read(None, storage.ReadRuntime(), deadline=deadline).revision
        )
        _dispose(port, entry, run_id, revision, status == "rejected", deadline)
        return None
    route = dict(raw_route)
    owner = _resolve_live_owner(runtime, run_id, local, route, deadline)
    soft = (
        report.state == "closed"
        and previous is not None
        and previous.business_feedback
        or report.state == "open"
        and "affected_operations" not in route
        and _proves_business_failure(runtime, report, operation)
    )
    if adopt and report.state == "open" and not soft and "affected_operations" not in route:
        route = contain_anomaly(
            runtime, report, AnomalyLocation(run_id, owner.run_id if owner else None)
        )
    expected: list[storage.ExpectedRevision] = []
    runtime_facts = None
    if run_id is None or adopt and relocating:
        view = port._read(None, storage.ReadRuntime(), deadline=deadline)
        if not isinstance(view.value, storage.RuntimeFacts) or view.revision is None:
            raise ValueError("Anomaly input requires the adopted Runtime.")
        if previous and previous.run_id is None and previous.fact_revision != view.revision:
            raise storage.StorageError(
                "revision_conflict", "Unbound anomaly source revision changed."
            )
        budget = runtime._control.read_budget(runtime.runtime_instance_id, "recovery")
        reports = tuple(
            item for item in view.value.unbound_anomalies if item.anomaly_id != report.anomaly_id
        )
        runtime_facts = replace(
            view.value,
            unbound_anomalies=(*reports, report) if run_id is None else reports,
            recovery_budget=to_json_dict(budget)
            if budget and run_id is None
            else view.value.recovery_budget,
        )
        expected.append(storage.ExpectedRevision(None, view.revision))
    revision = facts.revision if facts is not None else expected[0].revision
    assert revision is not None
    commit_id = new_global_id("anomaly_commit")
    writes: tuple[storage.RunWrite, ...] = ()
    originals: tuple[storage.OriginalRecord, ...] = ()
    mutation = None
    if facts is not None:
        assert run_id is not None
        ready = _run_changes(
            runtime, facts, report, previous, route, operation, adopt=adopt, soft=soft
        )
        if ready is None:
            _dispose(port, entry, run_id, revision, False, deadline)
            if previous is not None and "affected_operations" in route:
                return AnomalyIngestOutcome(
                    AnomalyReportResult(report.anomaly_id, "duplicate", "located", run_id),
                    previous.report,
                    owner.run_id if owner else None,
                    owner.generation if owner else None,
                    previous.business_feedback,
                )
            return None
        route, changes = ready
        expected.append(storage.ExpectedRevision(run_id, revision))
        source, delta, mutation = port._prepare(
            run_id, changes, revision, reads, deadline=deadline, detached=local is None
        )
        writes = (storage.RunWrite(run_id, delta),)
        originals = mutation_originals(
            port._runtime_instance_id,
            source,
            delta,
            replace(mutation, commit_id=commit_id),
            report.observed_at,
            port._record_receivers,
        )
    if adopt:
        originals += _observed(port, run_id, report, route, revision + 1, soft, relocating)
    commit = storage.StorageCommit(
        commit_id,
        port._scope(run_id),
        tuple(expected),
        runtime_facts=runtime_facts,
        run_writes=writes,
        originals=originals,
        inbox_update=_disposition(entry, run_id, rejected=False),
    )
    port._commit_queue_write(port._budget_originals(commit, entry.created_at, deadline), deadline)
    if adopt and not soft and owner is not None:
        runtime._control.mark_recovery_activity(owner.run_id, require_refresh=True)
    if mutation is not None and local is not None:
        assert run_id is not None
        if mutation.after.planning_input_revision != mutation.before.planning_input_revision:
            runtime._control.notify(run_id, mutation.after.planning_input_revision)
        port._notify_input_settled(run_id)
    return AnomalyIngestOutcome(
        AnomalyReportResult(
            report.anomaly_id, "accepted", "located" if run_id else "unbound", run_id
        ),
        report,
        owner.run_id if owner else None,
        owner.generation if owner else None,
        soft,
    )


def _run_changes(
    runtime: AgentRuntime,
    facts: RunFactSlice,
    report: AnomalyReport,
    previous: storage.StoredAnomaly | None,
    route: dict[str, object],
    operation: OperationRecord | None,
    *,
    adopt: bool,
    soft: bool,
) -> tuple[dict[str, object], RunChanges] | None:
    """Preserve a real local cutoff even when a newer observation won source arbitration."""
    run_id = facts.header.run_id
    metadata = dict(facts.header.metadata)
    routes = metadata.get("anomaly_routes", {})
    if not isinstance(routes, Mapping):
        raise ValueError("Canonical anomaly routes require a mapping.")
    prior_route = routes.get(report.anomaly_id)
    add_containment = (
        previous is not None
        and anomaly_source(previous.report) == anomaly_source(report)
        and isinstance(prior_route, Mapping)
        and "affected_operations" not in prior_route
        and "affected_operations" in route
    )
    if not adopt and not add_containment:
        return None
    if isinstance(prior_route, Mapping):
        if add_containment:
            route = {
                **prior_route,
                "affected_operations": route["affected_operations"],
                "affected_run_ids": route["affected_run_ids"],
            }
        else:
            route = dict(prior_route)
    elif operation is not None:
        route.update(device_id=operation.ref.device_id, dispatch_epoch=operation.ref.dispatch_epoch)
    metadata["anomaly_routes"] = {**routes, report.anomaly_id: route}
    local = runtime._control.find_snapshot(run_id)
    if local is not None and local.root_run_id == run_id:
        budget = runtime._control.read_budget(run_id, "recovery")
        if budget is not None:
            metadata["recovery_budget"] = to_json_dict(budget)
    change = RecordSoftAnomaly(report) if soft else RecordRecoveryAnomaly(report)
    changes = (change, SetMetadata(metadata)) if adopt else (SetMetadata(metadata),)
    return route, RunChanges(changes, report.observed_at)


def _observed(
    port: RunStatePortImpl,
    run_id: str | None,
    report: AnomalyReport,
    route: dict[str, object],
    revision: int,
    soft: bool,
    relocating: bool,
) -> tuple[storage.OriginalRecord, ...]:
    scope = run_id or "unbound"
    record = LifecycleRecord(
        f"{port._runtime_instance_id}:anomaly:{report.anomaly_id}:{report.revision}:{scope}",
        port._runtime_instance_id,
        run_id,
        "anomaly_located" if relocating else "anomaly_observed",
        revision + 1,
        report.observed_at,
        {
            "anomaly": to_json_dict(report),
            "run_id": run_id,
            "business_feedback": soft,
            "original_route": route,
        },
    )
    return (
        storage.OriginalRecord(
            storage.OriginalRef(f"anomaly:{report.anomaly_id}:{report.revision}", revision, run_id),
            report,
        ),
        storage.OriginalRecord(
            storage.OriginalRef(record.record_id, 1, run_id), record, port._record_receivers
        ),
    )


def _disposition(
    entry: storage.RunInboxEntry, run_id: str | None, *, rejected: bool
) -> storage.RunInboxUpdate:
    return storage.RunInboxUpdate(
        entry.seq,
        "rejected" if rejected else "applied",
        entry.message.target_run_id if run_id is None else None,
    )


def _dispose(
    port: RunStatePortImpl,
    entry: storage.RunInboxEntry,
    run_id: str | None,
    revision: int | None,
    rejected: bool,
    deadline: Deadline,
) -> None:
    port._commit_queue_write(
        storage.StorageCommit(
            new_global_id("anomaly_inbox"),
            port._scope(run_id),
            (storage.ExpectedRevision(run_id, revision),),
            inbox_update=_disposition(entry, run_id, rejected=rejected),
        ),
        deadline,
    )


def _matches_operation(report: AnomalyReport, operation: OperationRecord | None) -> bool:
    if operation is None or operation.ref.run_id != report.run_id:
        return False
    ref = operation.ref
    if report.affected_device_ids and ref.device_id not in report.affected_device_ids:
        return False
    return report.action_id is None or (
        ref.decision_group_id is not None
        and ref.decision_index is not None
        and report.action_id == decision_action_id(ref.decision_group_id, ref.decision_index)
    )


def _proves_business_failure(
    runtime: AgentRuntime, report: AnomalyReport, proof: OperationRecord | None
) -> bool:
    return (
        proof is not None
        and proof.settlement_basis == "provider"
        and proof.ref.status == "failed"
        and proof.outcome == "none"
        and proof.source_evidence is not None
        and proof.error is not None
        and report.error is not None
        and report.error.code in runtime._scene_profile.soft_anomaly_codes
        and stable_json_hash(to_json_dict(proof.error))
        == stable_json_hash(to_json_dict(report.error))
        and set(report.affected_device_ids)
        == ({proof.ref.device_id} if proof.ref.device_id else set())
    )
