"""Fund ordinary planning from changed shared facts and actual device restrictions."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future
from functools import partial
from typing import TYPE_CHECKING

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.harness.recovery.contracts import RecoveryContext
from lagrange_os.harness.session.facts import RunChanges, RunFactSlice, SetMetadata, SetPlanning
from lagrange_os.harness.session.state_port import (
    RunEvidencePending,
    RunMutationResult,
    RunRevisionConflict,
)
from lagrange_os.runtime.control import ControlSnapshot
from lagrange_os.runtime.runs.control_input import sync_control_input
from lagrange_os.runtime.runs.state._recovery_reads import (
    RecoveryProjection,
    is_in_canonical_scope,
    load_recovery_projection,
    revalidate_projection,
    tree_anomaly_owners,
)
from lagrange_os.runtime.runs.state.capture import recovery_context_from_facts
from lagrange_os.runtime.runs.terminal_settlement import current_finish_input

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime

RECOVERY_INPUT_DIGEST = "recovery_shared_input_digest"
_LOGGER = get_structured_logger(__name__)


def shared_recovery_input_digest(runtime: AgentRuntime, facts: RunFactSlice) -> str | None:
    """Identify the detached input whose original owner does not fund this Run's input.

    This acknowledgement stores no cause or execution body. Own fact updates already
    advance their planning input, and recovery resume owns the planning gate change.
    Physical fences are independent and therefore remain part of this input.
    """
    run_id = facts.header.run_id
    context = runtime._state_port.read_recovery(run_id, expected_revision=facts.revision)
    return _shared_digest(facts, context)


def _shared_digest(
    facts: RunFactSlice, context: RecoveryContext | None, *, include_fences: bool = True
) -> str | None:
    run_id = facts.header.run_id
    if context is None:
        return None
    owned = {report.anomaly_id for report in facts.header.recovery_anomalies}
    reports = tuple(
        sorted(
            (report for report in context.anomalies if report.anomaly_id not in owned),
            key=lambda report: report.anomaly_id,
        )
    )
    records = tuple(
        sorted(
            (
                record
                for record in context.affected_operation_records
                if record.ref.run_id != run_id
            ),
            key=lambda record: (record.ref.run_id, record.ref.operation_id),
        )
    )
    # Physical restrictions always select affected operations. Only their own IDs
    # can stop being planner input after a successful business assessment.
    fences = context.blocked_device_ids if include_fences else ()
    if not reports and not records and not fences:
        return None
    return stable_json_hash(
        {
            "anomalies": [to_json_dict(report) for report in reports],
            "operations": [to_json_dict(record) for record in records],
            "blocked_device_ids": sorted(fences),
        }
    )


def refresh_recovery_inputs(runtime: AgentRuntime, root_id: str) -> None:
    """Commit each live observer's changed input once through its original state port.

    The digest and planning revision share one commit. An unknown response retains
    that original commit; it cannot acknowledge the input or create a second body.
    """
    port, control = runtime._state_port, runtime._control
    _, refresh_token = control.recovery_refresh_state(root_id)
    deadline = Deadline(port._call_timeout_s)
    with port._query_use(root_id):
        root = control.find_snapshot(root_id)
        if root is None or root.closing or root.terminal is not None or root.recovery_blocked:
            return
        observers = control.active_observers(root_id)
        if not observers:
            control.clear_recovery_refresh(root_id, refresh_token, clear_activity=False)
            return
        owners = tree_anomaly_owners(port, root_id, deadline=deadline)
        observer_facts = {
            obs.run_id: port.read_facts(obs.run_id, deadline=deadline) for obs in observers
        }
        inputs = _collect_changed_inputs(
            runtime, root, observers, observer_facts, owners, deadline=deadline
        )
    for source, digest in inputs:
        future = port._writer.submit(
            source.header.run_id, partial(_commit_input, runtime, source, digest)
        )
        future.add_done_callback(partial(_input_committed, runtime, root_id, source.header.run_id))
    _notify_confirmed_inputs(
        runtime,
        observer_facts,
        committed=frozenset(source.header.run_id for source, _ in inputs),
    )
    clear_activity = (
        not owners and not root.fenced_device_ids and all(digest is None for _, digest in inputs)
    )
    control.clear_recovery_refresh(root_id, refresh_token, clear_activity=clear_activity)


def _collect_changed_inputs(
    runtime: AgentRuntime,
    root: ControlSnapshot,
    observers: tuple[ControlSnapshot, ...],
    observer_facts: Mapping[str, RunFactSlice],
    owners: tuple[tuple[str, int], ...],
    *,
    deadline: Deadline,
) -> tuple[tuple[RunFactSlice, str | None], ...]:
    port = runtime._state_port
    root_id = root.run_id
    if (
        not owners
        and not root.fenced_device_ids
        and all(_observed_digest(source) is None for source in observer_facts.values())
    ):
        after_owners = tree_anomaly_owners(port, root_id, deadline=deadline)
        if after_owners:
            raise RunRevisionConflict(after_owners[0][0], 0, after_owners[0][1])
        _revalidate_refresh_scopes(runtime, root, observers, observer_facts, deadline=deadline)
        return ()
    projection = load_recovery_projection(
        port,
        owners,
        scope_run_id=root_id,
        fenced_device_ids=root.fenced_device_ids,
        deadline=deadline,
        preloaded_facts=observer_facts,
    )
    inputs = _project_observer_inputs(
        runtime, observers, observer_facts, projection, deadline=deadline
    )
    revalidate_projection(
        port, root_id, projection, fenced_device_ids=root.fenced_device_ids, deadline=deadline
    )
    _revalidate_refresh_scopes(runtime, root, observers, observer_facts, deadline=deadline)
    return inputs


def _project_observer_inputs(
    runtime: AgentRuntime,
    observers: tuple[ControlSnapshot, ...],
    observer_facts: Mapping[str, RunFactSlice],
    projection: RecoveryProjection,
    *,
    deadline: Deadline,
) -> tuple[tuple[RunFactSlice, str | None], ...]:
    port = runtime._state_port
    changed: list[tuple[RunFactSlice, str | None]] = []
    scope_cache: dict[tuple[str, str], bool] = {}
    for obs in observers:
        source = observer_facts[obs.run_id]
        records = tuple(
            r
            for r in projection.records
            if is_in_canonical_scope(
                port, r.ref.run_id, obs.run_id, deadline=deadline, cache=scope_cache
            )
        )
        context = recovery_context_from_facts(
            obs.run_id,
            projection.reports,
            records,
            recovery_blocked=obs.recovery_blocked,
            fenced_device_ids=obs.fenced_device_ids,
            affected_identities=projection.identities,
        )
        digest = _shared_digest(
            source, context, include_fences=not current_finish_input(source, obs.generation)
        )
        if digest != _observed_digest(source):
            changed.append((source, digest))
    return tuple(changed)


def _revalidate_refresh_scopes(
    runtime: AgentRuntime,
    root: ControlSnapshot,
    observers: tuple[ControlSnapshot, ...],
    observer_facts: Mapping[str, RunFactSlice],
    *,
    deadline: Deadline,
) -> None:
    control = runtime._control
    after_root = control.find_snapshot(root.run_id)
    if after_root is None:
        raise RunEvidencePending("Root Run retired during recovery refresh.")
    if (
        after_root.generation,
        after_root.recovery_blocked,
        after_root.fenced_device_ids,
        after_root.closing,
        after_root.terminal is not None,
    ) != (
        root.generation,
        root.recovery_blocked,
        root.fenced_device_ids,
        root.closing,
        root.terminal is not None,
    ):
        raise RunEvidencePending("Root recovery authority changed during refresh.")
    for obs in observers:
        after = control.find_snapshot(obs.run_id)
        source = observer_facts[obs.run_id]
        if after is None:
            raise RunEvidencePending("Observer Run retired during recovery refresh.")
        if (
            after.fenced_device_ids != obs.fenced_device_ids
            or after.recovery_blocked != obs.recovery_blocked
        ):
            raise RunEvidencePending("Observer recovery authority changed during refresh.")
        runtime._state_port.read_facts(
            obs.run_id, expected_revision=source.revision, deadline=deadline
        )


def _observed_digest(facts: RunFactSlice) -> object:
    return facts.header.metadata.get(RECOVERY_INPUT_DIGEST)


def _commit_input(
    runtime: AgentRuntime, source: RunFactSlice, digest: str | None
) -> RunMutationResult:
    run_id = source.header.run_id
    revision = source.header.planning_input_revision + 1
    return runtime._state_port.apply(
        run_id,
        RunChanges(
            (
                SetPlanning(input_revision=revision, non_result_revision=revision),
                SetMetadata({**source.header.metadata, RECOVERY_INPUT_DIGEST: digest}),
            ),
            now_iso(),
        ),
        expected_revision=source.revision,
    )


def _notify_confirmed_inputs(
    runtime: AgentRuntime,
    observer_facts: Mapping[str, RunFactSlice],
    *,
    committed: frozenset[str] = frozenset(),
) -> None:
    # Resolving a lost ACK can leave the original notification after the digest advanced.
    for run_id, source in observer_facts.items():
        if run_id in committed or RECOVERY_INPUT_DIGEST not in source.header.metadata:
            continue
        if any(
            ticket.purpose == "input"
            and ticket.input_revision == source.header.planning_input_revision
            for ticket in runtime._control.notifications(run_id)
        ):
            sync_control_input(runtime, run_id)


def _input_committed(
    runtime: AgentRuntime, root_id: str, run_id: str, future: Future[RunMutationResult]
) -> None:
    """Acknowledge the original input after its writer exits, leaving recovery workers free."""
    try:
        result = future.result()
    except RunRevisionConflict:
        if runtime._control.mark_recovery_activity(root_id, require_refresh=True):
            runtime._recovery.submit(root_id)
        return
    except Exception as error:
        _LOGGER.error(
            "Recovery input projection failed.",
            extra=structured_log_extra(run_id=run_id, error_type=type(error).__name__),
        )
        return
    sync_control_input(runtime, run_id, result.after)
