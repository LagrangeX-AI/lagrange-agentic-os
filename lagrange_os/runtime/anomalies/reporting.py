"""Append original anomalies after any required immediate physical containment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from lagrange_os.common.contract_copy import UnsupportedCopyProtocol, copy_contract_input
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.recovery.lifecycle import (
    anomaly_source,
    arbitrate_anomaly,
)
from lagrange_os.runtime.anomalies.contracts import AnomalyReportResult
from lagrange_os.runtime.anomalies.location import AnomalyLocation, locate_anomaly
from lagrange_os.runtime.recovery.isolation import isolation_source
from lagrange_os.runtime.runs.state.inbox import callback_message

if TYPE_CHECKING:
    from lagrange_os.runtime.control import AcceptanceTicket
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def report_anomaly(runtime: AgentRuntime, report: AnomalyReport) -> AnomalyReportResult:
    """Protect physical execution locally, then append without an in-memory retry ledger."""
    if not isinstance(report, AnomalyReport):
        raise TypeError("report_anomaly expects AnomalyReport.")
    try:
        report = copy_contract_input(report)
    except UnsupportedCopyProtocol:
        return _rejected(report, "runtime.anomaly.invalid_input", "Anomaly input is invalid.")
    if not runtime._anomaly_ingress_ready:
        return _rejected(
            report, "runtime.anomaly.ingress_not_ready", "Anomaly ingress is not ready."
        )
    released = runtime._control.devices.released_isolations
    replay = (
        released
        and report.state == "open"
        and any(isolation_source(report, key).key in released for key in report.affected_device_ids)
    )
    location = AnomalyLocation(report.run_id, None) if replay else locate_anomaly(runtime, report)
    guard = None
    try:
        try:
            guard, hard_fault = _begin_append(runtime, report, location)
        except RuntimeError:
            if not runtime._control.is_closing:
                raise
            return _rejected(report, "runtime.closed", "Runtime anomaly ingress is closed.")
        return _append_report(runtime, report, location, hard_fault)
    finally:
        if guard is not None:
            runtime._control.calls.release_exec_guard(guard)
            if runtime._control.is_closing:
                runtime._notify_close_progress()
            elif report.state == "closed" and report.affected_device_ids:
                runtime._recovery.notify_device_fences(report.affected_device_ids)


def _begin_append(
    runtime: AgentRuntime, report: AnomalyReport, location: AnomalyLocation
) -> tuple[AcceptanceTicket, bool]:
    """Protect new fences from recovery against the previous stored report until Inbox handoff."""
    hard_fault = report.state == "open" and not _is_proven_business_failure(
        runtime, location.run_id, report
    )
    try:
        return runtime._control.incoming.begin_anomaly_append(location.run_id), hard_fault
    except BufferError:
        # A full input queue leaves the original with its source. Stop cannot wait.
        if hard_fault:
            contain_anomaly(runtime, report, location)
        raise


def _append_report(
    runtime: AgentRuntime,
    report: AnomalyReport,
    location: AnomalyLocation,
    hard_fault: bool,
) -> AnomalyReportResult:
    """Keep the original storage route even if a peer has since claimed the device."""
    port = runtime._state_port
    # An explicit Run can stop its own calls immediately. A device-only
    # report may belong to a retired owner, so resolve its stored route first.
    route: dict[str, object] | None = (
        contain_anomaly(runtime, report, location) if hard_fault and report.run_id else None
    )
    try:
        previous = port.read_anomaly(report.anomaly_id)
    except (BufferError, TimeoutError, RuntimeError):
        if hard_fault and route is None:
            contain_anomaly(runtime, report, location)
        raise
    run_id = previous.run_id if previous and previous.run_id else location.run_id
    if run_id != location.run_id:
        location = AnomalyLocation(run_id, None)
        route = location.original()
    if report.state == "closed":
        route = {"run_id": run_id, "root_run_id": location.root_run_id}
    elif route is None:
        route = (
            contain_anomaly(runtime, report, location)
            if hard_fault
            and arbitrate_anomaly(previous.report if previous else None, report)
            in {"accepted", "duplicate"}
            else location.original(contained=False)
        )
    entry = port.append_inbox(
        callback_message(
            run_id or runtime.runtime_instance_id,
            "anomaly",
            {"report": to_json_dict(report), "route": route},
        )
    )
    status: Literal["accepted", "duplicate", "stale", "rejected", "pending"]
    if entry.status == "pending":
        status = "pending"
    elif entry.status == "rejected":
        status = "rejected"
    else:
        stored = port.read_anomaly(report.anomaly_id)
        status = arbitrate_anomaly(stored.report if stored is not None else None, report)
    if status == "rejected":
        return _rejected(
            report, "runtime.anomaly.conflict", "Original anomaly scope or content conflicts."
        )
    return AnomalyReportResult(
        report.anomaly_id, status, "located" if run_id else "unbound", run_id
    )


def contain_anomaly(
    runtime: AgentRuntime, report: AnomalyReport, location: AnomalyLocation
) -> dict[str, object]:
    """Issue local cutoff and Stop before returning the actual containment route."""
    from lagrange_os.runtime.operations.cancellation import request_stop

    containment = runtime._control.incoming.contain_anomaly(
        report.anomaly_id,
        report.revision,
        stable_json_hash({"source": anomaly_source(report)}),
        stable_json_hash(
            {
                "devices": sorted(report.affected_device_ids),
                "error": to_json_dict(report.error) if report.error else None,
            }
        ),
        run_id=location.run_id,
        root_run_id=location.root_run_id,
        device_ids=report.affected_device_ids,
        operation_id=report.operation_id,
        action_id=report.action_id,
        isolation_sources=tuple(
            isolation_source(report, key) for key in report.affected_device_ids
        ),
    )
    if report.affected_device_ids and not containment.device_ids:
        return AnomalyLocation(report.run_id, None).original()
    for root_id in containment.affected_root_run_ids:
        current = runtime._control.find_snapshot(root_id)
        if current is not None:
            request_stop(
                runtime,
                root_id,
                reason="Original anomaly requires containment.",
                recovery_generation=current.generation,
            )
    runtime._recovery.ensure_budget(location.root_run_id or runtime.runtime_instance_id)
    if (resources := getattr(runtime, "_device_resources", None)) is not None:
        for device_id in containment.device_ids:
            resources.publish_status(device_id)
    return location.original(containment.affected_operations, containment.affected_run_ids)


def _is_proven_business_failure(
    runtime: AgentRuntime, run_id: str | None, report: AnomalyReport
) -> bool:
    """Use only previously observed physical proof for initial nonblocking classification."""
    return (
        run_id is not None
        and report.operation_id is not None
        and report.error is not None
        and report.error.code in runtime._scene_profile.soft_anomaly_codes
        and runtime._control.incoming.matches_business_failure(
            run_id,
            report.operation_id,
            error_digest=stable_json_hash(to_json_dict(report.error)),
            device_ids=report.affected_device_ids,
        )
    )


def _rejected(report: AnomalyReport, code: str, message: str) -> AnomalyReportResult:
    return AnomalyReportResult(report.anomaly_id, "rejected", error=runtime_error(code, message))
