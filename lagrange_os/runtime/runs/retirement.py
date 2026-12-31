"""Prove canonical completion before releasing a whole tree's local object graph."""

from __future__ import annotations

from collections.abc import Callable
from threading import Timer
from typing import TYPE_CHECKING

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.harness.recovery.lifecycle import anomaly_source
from lagrange_os.harness.session.facts import RunFactSlice, RunReadSet
from lagrange_os.harness.session.reporting import LifecycleRecord
from lagrange_os.harness.session.state_port import (
    RunEvidencePending,
    RunRevisionConflict,
)
from lagrange_os.runtime.anomalies.routes import (
    affected_branch_run_ids,
    affected_operation_bindings,
)
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control._state import publish_control_wakes
from lagrange_os.runtime.runs.state._recovery_reads import tree_anomaly_owners
from lagrange_os.runtime.runs.state.reads import _require_completed_history
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.control.retirement import SubtreeCandidate
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def retire_completed_tree(runtime: AgentRuntime, run_id: str) -> tuple[str, ...]:
    """Keep the original cleanup owner independent of the next root's slot."""
    retired = _retire(runtime, run_id, subtree=False)
    if not retired and (local := runtime._control.find_snapshot(run_id)) is not None:
        runtime._control.release_root_slot(local.root_run_id)
    return retired


def retire_completed_subtree(runtime: AgentRuntime, run_id: str) -> tuple[str, ...]:
    """Release a settled child while preserving its live ancestors and pending reports."""
    return _retire(runtime, run_id, subtree=True)


def retire_settled_subtree_chain(runtime: AgentRuntime, run_id: str) -> bool:
    """Retire a settled child subtree and any newly unblocked settled non-root ancestors."""
    retired_any = False
    current: str | None = run_id
    while current is not None:
        local = runtime._control.find_snapshot(current)
        if local is None or local.root_run_id == current or not local.cleanup_settled:
            break
        try:
            parent_id = runtime._control.parent_run_id(current)
        except KeyError:
            break
        if not retire_completed_subtree(runtime, current):
            break
        retired_any = True
        current = parent_id
    if retired_any and current is not None:
        from lagrange_os.runtime.runs.cleanup import resume_run_cleanup

        resume_run_cleanup(runtime, current)
        # Removing a child invalidates a concurrent whole-tree proof. A settled
        # root has no cleanup worker left to signal another membership check.
        root = runtime._control.find_snapshot(current)
        if root is not None and root.root_run_id == current and root.cleanup_settled:
            retire_completed_tree(runtime, current)
    return retired_any


def retire_settled_tree_subtrees(runtime: AgentRuntime, root_id: str) -> None:
    """Retire non-root children already settled under root_id."""
    for member_id, _, settled in runtime._control.tree_members(root_id):
        if settled and member_id != root_id:
            retire_settled_subtree_chain(runtime, member_id)


def _verify_retirement_storage(
    runtime: AgentRuntime,
    run_id: str,
    members: tuple[str, ...],
    candidate: SubtreeCandidate | None,
    deadline: Deadline,
) -> tuple[tuple[str, int], ...] | None:
    port = runtime._state_port
    with port._query_use(None):
        owners: tuple[tuple[str, int], ...] | None = None
        if candidate is not None:
            if not _parent_delegation_settled(runtime, candidate.parent_run_id, run_id, deadline):
                return None
            owners = _verified_subtree_anomaly_owners(
                runtime, candidate.root_run_id, frozenset(members), deadline
            )
            if owners is None:
                return None
        for key in members:
            if port._read_owned(key, storage.ReadRunInbox(limit=1), deadline=deadline).value:
                return None
        versions: list[tuple[str, int]] = []
        for key in members:
            revision = _completed_original_revision(runtime, key, deadline)
            if revision is None:
                return None
            versions.append((key, revision))
        if (
            candidate is not None
            and tree_anomaly_owners(port, candidate.root_run_id, deadline=deadline) != owners
        ):
            return None
        return tuple(versions)


def _retire(runtime: AgentRuntime, run_id: str, *, subtree: bool) -> tuple[str, ...]:
    control = runtime._control
    candidate = control.retirement.subtree_candidates(run_id) if subtree else None
    if subtree and candidate is None:
        return ()
    members = candidate.members if candidate else control.retirement.candidates(run_id)
    if not members:
        return ()
    writer = runtime._state_port._writer
    idle = writer.idle_proof(members)
    if idle is None:
        return ()
    try:
        # This verifier is a Runtime storage reader, not another tree user.
        # Its own exit must never manufacture the next retirement attempt.
        deadline = Deadline(runtime._scene_profile.call_timeout_s)
        revisions = _verify_retirement_storage(runtime, run_id, members, candidate, deadline)
        if revisions is None:
            return ()
    except (RunEvidencePending, RunRevisionConflict, OSError):
        return ()
    except storage.StorageError as error:
        if error.code not in {"storage_timeout", "backend_unavailable"}:
            raise
        return ()

    def release_owner() -> tuple[
        tuple[str, ...], tuple[Callable[[], None], ...], tuple[Timer, ...]
    ]:
        claim = runtime._control.retirement.claim(
            run_id, revisions, query_resource_id=runtime._storage_resource_id, subtree=candidate
        )
        for key in claim[0]:
            writer.forget(key)
        return claim

    claim = writer.use_idle_proof(idle, release_owner)
    if claim is None:
        return ()
    retired, callbacks, timers = claim
    publish_control_wakes(callbacks)
    for timer in timers:
        timer.cancel()
    for key in retired:
        runtime._components.pop(key, None)
        runtime._control.abandoned.retire(key)
    if (
        retired
        and not runtime._control.is_closing
        and any(
            device.run_id is None and device.fenced
            for device in runtime._control.devices.device_snapshots()
        )
    ):
        runtime._recovery.submit(runtime.runtime_instance_id)
    return retired


def _completed_original_revision(
    runtime: AgentRuntime, run_id: str, deadline: Deadline
) -> int | None:
    port = runtime._state_port
    facts = port._read_owned(run_id, storage.ReadRunFacts(), deadline=deadline).value
    if not isinstance(facts, RunFactSlice):
        return None
    try:
        _require_completed_history(facts.header.status, facts.header.metadata)
    except RuntimeContractError:
        return None
    original = port._read_owned(
        run_id, storage.ReadCleanupOriginal(facts.revision), deadline=deadline
    ).value
    if not isinstance(original, storage.OriginalRecord) or not isinstance(
        original.payload, LifecycleRecord
    ):
        return None
    if original.reference.run_id != run_id or original.payload.phase != "cleanup":
        return None
    if (
        original.payload.run_id != run_id
        or original.payload.runtime_instance_id != runtime.runtime_instance_id
    ):
        return None
    try:
        _require_completed_history(facts.header.status, {"cleanup": original.payload.facts})
    except RuntimeContractError:
        return None
    return facts.revision


def retire_closed_anomalies(runtime: AgentRuntime) -> None:
    """Release bounded ingress metadata only against its exact canonical closed source."""
    originals = runtime._control.retirement.anomalies()
    if not originals:
        return
    with runtime._state_port._query_use(None):
        for anomaly_id, metadata in originals:
            stored = runtime._state_port._read_owned(None, storage.ReadAnomaly(anomaly_id)).value
            if isinstance(stored, storage.StoredAnomaly) and (
                stored.report.state == "closed"
                and stored.report.revision >= metadata.revision
                and stable_json_hash({"source": anomaly_source(stored.report)})
                == metadata.identity_digest
            ):
                runtime._control.retirement.release_anomaly(anomaly_id, metadata)


def _parent_delegation_settled(
    runtime: AgentRuntime, parent_id: str, child_id: str, deadline: Deadline
) -> bool:
    result = runtime._state_port._read_owned(
        parent_id,
        storage.ReadRunFacts(RunReadSet(operation_ids=(child_id,))),
        deadline=deadline,
    ).value
    if not isinstance(result, RunFactSlice):
        return False
    delegation = result.operations.get(child_id)
    return delegation is None or delegation.ref.status != "pending"


def _facts_reference_members(facts: RunFactSlice, members: frozenset[str]) -> bool:
    if any(report.run_id in members for report in facts.header.recovery_anomalies):
        return True
    if any(item.target.run_id in members for item in facts.header.recovery_verifications):
        return True
    if any(run_id in members for run_id, _, _, _ in affected_operation_bindings((facts,))):
        return True
    return any(branch in members for branch in affected_branch_run_ids((facts,)))


def _verified_subtree_anomaly_owners(
    runtime: AgentRuntime, root_id: str, members: frozenset[str], deadline: Deadline
) -> tuple[tuple[str, int], ...] | None:
    port = runtime._state_port
    owners = tree_anomaly_owners(port, root_id, deadline=deadline)
    for owner_id, revision in owners:
        if owner_id in members:
            return None
        facts = port.read_facts(owner_id, expected_revision=revision, deadline=deadline)
        if _facts_reference_members(facts, members):
            return None
    return owners
