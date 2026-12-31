"""Single-device reuse decisions, separate from canonical operation and anomaly outcomes."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from uuid import uuid4

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.device_api.contracts.initialization import IsolationSendFailed
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control.incoming import IsolationRelease, IsolationSource
from lagrange_os.runtime.runs.runtime_state import resolve_runtime_commit, submit_runtime_commit
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.control import DeviceLease
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def isolation_source(report: AnomalyReport, device_id: str) -> IsolationSource:
    """Identify the exact source observation for just one affected device."""
    key = stable_json_hash({"anomaly": to_json_dict(report), "device": device_id})
    return IsolationSource(key, report.anomaly_id if report.device_owned_hold else None)


def operation_key(record: OperationRecord) -> str:
    """Identify the dispatch independently of later stop, effect and provider evidence."""
    ref = record.ref
    return stable_json_hash(
        {
            "run": ref.run_id,
            "operation": ref.operation_id,
            "device": ref.device_id,
            "epoch": ref.dispatch_epoch,
        }
    )


def released_operation(record: OperationRecord, released: Mapping[str, object]) -> bool:
    """An explicit release covers only the original dispatch."""
    return bool(released and operation_key(record) in released)


def _read_holds(
    runtime: AgentRuntime, sources: tuple[IsolationSource, ...]
) -> dict[str, AnomalyReport | None]:
    # Containment can precede Inbox persistence. Absence never proves closure.
    holds: dict[str, AnomalyReport | None] = {}
    for source in sources:
        if source.hold_id is not None:
            current = runtime._state_port.read_anomaly(source.hold_id)
            holds[source.hold_id] = current.report if current is not None else None
    return holds


def release_device_isolation(
    runtime: AgentRuntime, device_id: str, *, isolation_id: str, request_id: str | None
) -> bool:
    """An explicit refusal or send failure ends this attempt. Only a closure settles a hold."""
    devices = runtime._control.devices
    captured = devices.isolation_sources(device_id, isolation_id)
    if captured is None:
        return False
    lease, sources = captured
    previous = lease.isolation_release
    if previous is not None:
        if previous.state == "pending":
            return False
        if previous.request_id == request_id:
            if previous.state == "send_failed":
                raise IsolationSendFailed()
            return False
    holds = [
        key
        for key, report in _read_holds(runtime, sources).items()
        if report is None or report.state != "closed"
    ]
    if not holds:
        return _commit_release(runtime, lease, isolation_id, sources)
    decision = IsolationRelease(isolation_id, request_id or str(uuid4()), "pending", sources)
    writes: list[Future[bool]] = []
    try:
        for hold_id in holds:
            if devices.isolation_sources(device_id, isolation_id) != captured:
                return False
            write = runtime._device_resources.request_isolation_release(
                device_id, hold_id, isolation_id, decision.request_id
            )
            if write is not None:
                writes.append(write)
    except IsolationSendFailed:
        if devices.record_isolation_release(lease, replace(decision, state="send_failed")):
            runtime._device_resources.publish_status(device_id)
        raise
    if devices.record_isolation_release(lease, decision):
        runtime._device_resources.publish_status(device_id)
        # Register after committing pending. A write that finished during
        # handoff invokes its callback immediately against the same request.
        for write in writes:
            write.add_done_callback(partial(_send_finished, runtime, device_id, decision))
        # The closure may already have arrived while the CONTROL write completed.
        runtime._recovery.submit(runtime.runtime_instance_id)
    return False


def _send_finished(
    runtime: AgentRuntime, device_id: str, decision: IsolationRelease, write: Future[bool]
) -> None:
    """A late failure can change only the pending request that owns this write."""
    if write.result():
        return
    devices = runtime._control.devices
    lease = devices.device_snapshot(device_id)
    if lease is None or lease.isolation_release != decision:
        return
    if devices.record_isolation_release(lease, replace(decision, state="send_failed")):
        runtime._device_resources.publish_status(device_id)


def complete_isolation_release(runtime: AgentRuntime, lease: DeviceLease) -> None:
    """Device-owned anomalies close in Runtime scope, even for a Run-owned device."""
    decision = lease.isolation_release
    if decision is None or decision.state != "pending" or lease.isolation_id is None:
        return
    holds = _read_holds(runtime, decision.sources).values()
    if any(
        report and report.rejected_release_request_id == decision.request_id for report in holds
    ):
        if runtime._control.devices.record_isolation_release(
            lease, replace(decision, state="rejected")
        ):
            runtime._device_resources.publish_status(lease.device_id)
        return
    if all(report and report.state == "closed" for report in holds):
        _commit_release(runtime, lease, decision.isolation_id, decision.sources)


def _commit_release(
    runtime: AgentRuntime,
    lease: DeviceLease,
    isolation_id: str,
    sources: tuple[IsolationSource, ...],
) -> bool:
    device_id = lease.device_id
    released = runtime._state_port._writer.submit(
        None,
        partial(_release_original, runtime, device_id, isolation_id, sources),
        notify_idle=False,
    ).result()
    if released and lease.run_id is not None:
        from lagrange_os.runtime.runs.work_notifications import input_settled

        # A concurrent return may have seen the Runtime writer busy. Once released,
        # this device no longer identifies its original owner in the fenced set.
        input_settled(runtime, lease.run_id)
    return released


def _release_original(
    runtime: AgentRuntime, device_id: str, isolation_id: str, expected: tuple[IsolationSource, ...]
) -> bool:
    devices = runtime._control.devices
    lease = devices.device_snapshot(device_id)
    if lease is None or not lease.isolation_id:
        return False
    decision = lease.isolation_release
    if decision is None or decision.state != "pending" or decision.isolation_id != isolation_id:
        if devices.isolation_sources(device_id, isolation_id) != (lease, expected):
            return False
    sources = tuple(item.key for item in expected)
    if lease.isolation_id == isolation_id and lease.fenced_operation is not None:
        record = runtime._state_port.read_operation(*lease.fenced_operation)
        if (
            record is None
            or record.ref.device_id != device_id
            or record.ref.dispatch_epoch != lease.fenced_epoch
        ):
            return False
        sources = (*sources, operation_key(record))
    released = devices.released_isolations
    if sources:
        released = _persist_release(runtime, sources, isolation_id)
    if not devices.release_isolation(lease, isolation_id, released=released):
        return False
    runtime._device_resources.publish_status(device_id)
    return True


def _persist_release(
    runtime: AgentRuntime, sources: tuple[str, ...], isolation_id: str
) -> Mapping[str, object]:
    """Use the existing Runtime writer, CAS and receipt resolution for the original sources."""
    if runtime._pending_runtime_commit is not None and not resolve_runtime_commit(runtime):
        raise RuntimeContractError(
            "runtime.storage.commit_unconfirmed", "Runtime storage remains unresolved."
        )
    row = runtime._state_port._read(None, storage.ReadRuntime())
    if not isinstance(row.value, storage.RuntimeFacts) or row.revision is None:
        raise RuntimeContractError("runtime.storage.invalid_read", "Missing Runtime facts.")
    current = row.value.released_isolations
    if all(source in current for source in sources):
        return current
    facts = replace(
        row.value, released_isolations={**dict.fromkeys(sources, isolation_id), **current}
    )
    request = storage.StorageCommit(
        f"release-isolation:{isolation_id}:{row.revision}",
        storage.StorageScope(runtime.runtime_instance_id),
        (storage.ExpectedRevision(None, row.revision),),
        runtime_facts=facts,
    )
    submit_runtime_commit(runtime, request)
    return facts.released_isolations
