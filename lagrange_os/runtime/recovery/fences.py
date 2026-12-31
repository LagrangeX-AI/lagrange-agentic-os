"""Release device isolation independently from root replanning eligibility."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from lagrange_os.device_api.contracts.initialization import (
    ReconnectCheck,
    ReconnectDisposition,
)
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.operations.contracts import (
    device_execution_has_ended,
    operation_requires_settlement,
)
from lagrange_os.harness.session.facts import RunReadSet
from lagrange_os.runtime.control.incoming import IsolationSource
from lagrange_os.runtime.recovery.isolation import complete_isolation_release, isolation_source
from lagrange_os.runtime.recovery.scope import RecoveryEvidence
from lagrange_os.runtime.storage import (
    ReadDeviceAnomalies,
    StoredAnomaly,
)

if TYPE_CHECKING:
    from lagrange_os.runtime.control import DeviceLease
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def _current_source(runtime: AgentRuntime, source: StoredAnomaly) -> bool:
    if source.run_id is None:
        return source.report.operation_id is None and source.report.action_id is None
    return runtime._control.is_current_run(source.run_id)


def _open_source(
    runtime: AgentRuntime, device_id: str, report: AnomalyReport
) -> IsolationSource | None:
    if report.state != "open" or device_id not in report.affected_device_ids:
        return None
    released = runtime._control.devices.released_isolations
    source = isolation_source(report, device_id)
    return None if source.key in released else source


def prepare_physical_guard(
    runtime: AgentRuntime,
    versions: tuple[tuple[str, int], ...],
    runtime_revision: int | None = None,
    *,
    allow_retired: bool = False,
    retired_revisions: tuple[tuple[str, int], ...] = (),
    on_stale: Callable[[], None] | None = None,
) -> Callable[[Callable[[], bool]], bool]:
    """Check persisted revisions and pending inboxes, then CAS the writer admission stamps."""
    expected = dict((*versions, *retired_revisions))
    if runtime_revision is not None:
        expected[runtime.runtime_instance_id] = runtime_revision
    port = runtime._state_port
    scopes = tuple(dict.fromkeys((*expected, runtime.runtime_instance_id)))
    current = (
        port.physical_evidence(scopes, allow_retired=True)
        if allow_retired or retired_revisions
        else port.physical_evidence(scopes)
    )
    if current is None:
        return lambda action: False
    revisions = dict(current[1])
    if any(revisions.get(key) != value for key, value in expected.items()):
        if on_stale is not None:
            on_stale()
        return lambda action: False
    proof, _ = current

    def claim(action: Callable[[], bool]) -> bool:
        outcome = port._writer.use_idle_proof(proof, action)
        if outcome is None and on_stale is not None:
            on_stale()
        return bool(outcome)

    return claim


def release_proven_device_fences(runtime: AgentRuntime, evidence: RecoveryEvidence) -> None:
    """Release the original fence using current control and canonical revisions, not proof age."""
    records_by_key = {(r.ref.run_id, r.ref.operation_id): r for r in evidence.records}
    for lease in evidence.fenced_leases:
        device_id = lease.device_id
        release_generation = None
        if "operation" in lease.fence_reasons and lease.fenced_operation is None:
            continue
        if lease.fenced_operation is not None:
            # A response retains the original restriction through both executions.
            # The closing Run (or late evidence after close) retires them together.
            if lease.recovery_dispatch is not None:
                continue
            original = records_by_key.get(lease.fenced_operation)
            if (
                original is None
                or original.ref.device_id != device_id
                or original.ref.dispatch_epoch != lease.fenced_epoch
                or not device_execution_has_ended(original)
                or operation_requires_settlement(original)
            ):
                continue
            proof = original.verified_effect or original.app_effect_inference
            if proof is not None and lease.isolation_id is not None:
                if (
                    proof.root_run_id != evidence.root_run_id
                    or proof.generation > evidence.generation
                    or proof.fence_revision != lease.fence_revision
                ):
                    continue
                release_generation = evidence.generation
        if any(_open_source(runtime, device_id, item) for item in evidence.anomalies):
            continue
        guard = prepare_physical_guard(
            runtime,
            evidence.source_revisions,
            evidence.runtime_revision,
            retired_revisions=evidence.retired_revisions,
            on_stale=lambda: runtime._recovery.submit(evidence.root_run_id),
        )
        if guard(
            partial(
                runtime._control.devices.release_device_fence,
                lease,
                source_revisions=evidence.source_revisions,
                runtime_revision=evidence.runtime_revision,
                proven_only=True,
                expected_generation=release_generation,
            )
        ):
            runtime._device_resources.notify_settled((evidence.root_run_id,))
            runtime._device_resources.publish_status(device_id)


def release_unbound_device_fences(runtime: AgentRuntime, *, run_cleanup: bool = False) -> None:
    """A closed no-Run source can release only the original still-unbound device lease."""
    snapshots = runtime._control.devices.device_snapshots()
    if not run_cleanup:
        pending = [item for item in snapshots if item.isolation_release is not None]
        for item in pending:
            complete_isolation_release(runtime, item)
        if pending:
            snapshots = runtime._control.devices.device_snapshots()
    leases = tuple(item for item in snapshots if item.run_id is None and item.fenced)
    if not leases:
        return
    read = runtime._state_port._read(
        None, ReadDeviceAnomalies(tuple(item.device_id for item in leases))
    )
    if not isinstance(read.value, tuple) or read.revision is None:
        raise TypeError("Storage returned invalid unbound device reasons.")
    if not all(isinstance(item, StoredAnomaly) for item in read.value):
        raise TypeError("Storage returned non-anomaly device reasons.")
    reports = tuple(
        item.report
        for item in read.value
        if isinstance(item, StoredAnomaly) and _current_source(runtime, item)
    )
    cached_versions: tuple[tuple[str, int], ...] | None = None
    for lease in leases:
        ended = None
        retired: tuple[tuple[str, int], ...] = ()
        key = lease.fenced_operation
        if key is not None and not run_cleanup:
            actions = lease.fenced_executions
            facts = runtime._state_port.read_facts(
                key[0], RunReadSet(operation_ids=tuple(op for op, _ in actions))
            )
            if all(
                (original := facts.operations.get(operation_id)) is not None
                and original.ref.device_id == lease.device_id
                and original.ref.dispatch_epoch == epoch
                and device_execution_has_ended(original)
                for operation_id, epoch in actions
            ):
                ended = key
                retired = ((key[0], facts.revision),)
        # ReadDeviceAnomalies indexes open sources. Closure removes the original
        # row; Control still checks its fence, Runtime revision and pending writes.
        reasons: tuple[str, ...] = ("scope",) if run_cleanup else ("scope", "anomaly")
        if any(_open_source(runtime, lease.device_id, report) for report in reports):
            reasons = ()
            if ended is None:
                continue
        if cached_versions is None:
            cached_versions = tuple(
                (key, runtime._state_port.read_control(key).state_revision)
                for key in runtime._control.current_run_ids()
            )
        guard = prepare_physical_guard(
            runtime,
            cached_versions,
            read.revision,
            retired_revisions=retired,
            on_stale=lambda: runtime._recovery.submit(runtime.runtime_instance_id),
        )
        if guard(
            partial(
                runtime._control.devices.release_unbound_device_fence,
                lease,
                runtime_revision=read.revision,
                release_reasons=reasons,
                ended_operation=ended,
            )
        ):
            runtime._device_resources.publish_status(lease.device_id)


def _reconnect_revision(runtime: AgentRuntime, lease: DeviceLease) -> int | None:
    """Project historical software causes from the same evidence used for physical admission."""
    port = runtime._state_port
    device_id = lease.device_id
    reasons = port._read(None, ReadDeviceAnomalies((device_id,)))
    if not isinstance(reasons.value, tuple):
        return None
    sources: set[IsolationSource] = set()
    for item in reasons.value:
        if not isinstance(item, StoredAnomaly):
            return None
        if not _current_source(runtime, item):
            continue
        source = _open_source(runtime, device_id, item.report)
        if source is not None:
            sources.add(source)
    if not sources:
        return reasons.revision
    if runtime._control.devices.record_reconnect_isolation(lease, frozenset(sources)):
        runtime._device_resources.publish_status(device_id)
    return None


def prepare_reconnect(
    runtime: AgentRuntime, device_id: str, physical_revision: int
) -> ReconnectCheck | ReconnectDisposition:
    """Capture the original lease and local responsibilities on the device worker."""
    control = runtime._control
    lease = control.devices.device_snapshot(device_id)
    if lease is None or "disconnect" not in lease.fence_reasons:
        return ReconnectDisposition.FINISHED
    if not control.devices.can_recheck_disconnect(lease, physical_revision):
        return ReconnectDisposition.WAIT
    port = runtime._state_port
    members = control.current_run_ids()

    revision = _reconnect_revision(runtime, lease)
    if revision is None:
        return ReconnectDisposition.WAIT

    def confirm(session_current: Callable[[], bool]) -> bool:
        # Other runs may progress while this device is waiting. Recheck it
        # inside the writer proof that covers the final Inbox read and publication.
        current = port.physical_evidence((*members, runtime.runtime_instance_id))
        if current is None or _reconnect_revision(runtime, lease) != revision:
            return False
        proof, _ = current
        release = partial(
            control.devices.confirm_reconnect,
            lease,
            physical_revision,
            members,
            session_current,
        )
        # Check session revocation under the writer and control locks.
        if not port._writer.use_idle_proof(proof, release):
            return False
        runtime._device_resources.publish_status(device_id)
        return True

    return ReconnectCheck(confirm)
