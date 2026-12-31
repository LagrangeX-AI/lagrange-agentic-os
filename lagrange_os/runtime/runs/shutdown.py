"""One bounded Runtime cleanup responsibility, advanced only by explicit input or actual exit."""

from __future__ import annotations

from concurrent.futures import Future, TimeoutError
from dataclasses import replace
from functools import partial
from threading import Event, get_ident
from time import monotonic
from typing import TYPE_CHECKING, Literal

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.time import now, now_iso, parse_iso
from lagrange_os.harness.session.run import RunResult
from lagrange_os.harness.session.state_port import RunEvidencePending, RunRevisionConflict
from lagrange_os.runtime.contracts.close_report import ExtensionResourceReport, RuntimeCloseReport
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control.work import WorkAdmissionSealed
from lagrange_os.runtime.execution_records.runtime_registration import publish_saved_runtime_reply
from lagrange_os.runtime.operations.cancellation import request_stop
from lagrange_os.runtime.runs.cleanup import cleanup_budget, request_run_cleanup, resume_run_cleanup
from lagrange_os.runtime.runs.registration import pending_registration_ids
from lagrange_os.runtime.runs.runtime_state import resolve_runtime_commit
from lagrange_os.runtime.runs.spawn import revisit_spawns
from lagrange_os.runtime.runs.wake import cancel_budget_timers, retire_finished_timers

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def close_runtime(
    runtime: AgentRuntime, *, scope: Literal["local", "scene"] = "scene"
) -> RuntimeCloseReport:
    """Seal before waiting; an unfinished actual worker remains visible after caller timeout."""
    if runtime._control.is_owned_thread(get_ident()):
        raise RuntimeContractError(
            "runtime.lifecycle.reentrant_close", "Cleanup cannot wait for its own actual worker."
        )
    previous = runtime._control.close_progress()
    if isinstance(previous, RuntimeCloseReport) and previous.complete:
        return _public_progress(runtime)
    runtime._control.cutoff(
        kind="close", reason="Runtime close", event_id="runtime-close", close_scope=scope
    )
    if hasattr(runtime, "_device_status_reporter"):
        runtime._device_status_reporter.stop(0.0)
    if (port := getattr(runtime, "_state_port", None)) is not None:
        port._writer.begin_close(runtime._scene_profile.cleanup_grace_timeout_s)
    if (hooks := getattr(runtime, "_hooks", None)) is not None:
        hooks.close()
    if hasattr(runtime, "_device_resources"):
        runtime._device_resources.request_cleanup_progress()
    request_stop(runtime, None, reason="Runtime close")
    storage_finalizing = storage_cleanup_started(runtime)
    if not storage_finalizing:
        cleanup_budget(runtime, runtime.runtime_instance_id)
        if hasattr(runtime, "_device_resources"):
            runtime._device_resources.close()
    deadline = monotonic() + min(runtime._scene_profile.call_timeout_s, 1.0)
    wake = Event()
    unsubscribe = (
        runtime._register_close_progress_callback(wake.set)
        if hasattr(runtime, "_register_close_progress_callback")
        else None
    )
    try:
        all_settled = _all_runs_settled(runtime)
        if _should_wait_active_close(
            runtime, previous, storage_finalizing, all_settled, unsubscribe
        ):
            _wait_until_work_settled(runtime, wake, deadline)
            current = _public_progress(runtime)
            if current.complete or monotonic() >= deadline:
                return current
            previous = runtime._control.close_progress()
            storage_finalizing = storage_cleanup_started(runtime)
        try:
            completion = _submit_close_work(runtime, previous, storage_finalizing)
        except WorkAdmissionSealed as failure:
            # A concurrent final worker can finish and seal admission after this
            # caller observes the open scope but before it submits its next pass.
            saved = runtime._control.close_progress()
            if isinstance(saved, RuntimeCloseReport) and saved.complete:
                return _public_progress(runtime)
            return _publish_worker_unavailable(runtime, failure)
        except Exception as failure:
            return _publish_worker_unavailable(runtime, failure)
        _wait_for_close_settlement(
            runtime,
            completion,
            wake,
            deadline,
            wait_workers=unsubscribe is not None and all_settled,
        )
    finally:
        if unsubscribe is not None:
            unsubscribe()
    return _public_progress(runtime)


def _should_wait_active_close(
    runtime: AgentRuntime,
    previous: object,
    storage_finalizing: bool,
    all_settled: bool,
    unsubscribe: object,
) -> bool:
    return (
        unsubscribe is not None
        and not storage_finalizing
        and all_settled
        and not _needs_delivery_drain(runtime, previous)
        and runtime._control.work.has_active_work()
    )


def _all_runs_settled(runtime: AgentRuntime) -> bool:
    if pending_registration_ids(runtime):
        return False
    for run_id in runtime._control.run_ids():
        local = runtime._control.find_snapshot(run_id)
        if local is not None and not local.cleanup_settled:
            return False
    return True


def _submit_close_work(
    runtime: AgentRuntime, previous: object, storage_finalizing: bool
) -> Future[None]:
    if not storage_finalizing:
        for run_id in pending_registration_ids(runtime):
            runtime._resume_start(run_id)
        _request_runs_close(runtime)
        revisit_spawns(runtime, None)
        if _needs_delivery_drain(runtime, previous):
            runtime._execution_report_delivery.drain(0.0)
    return runtime._work.submit("cleanup", runtime.runtime_instance_id)


def _needs_delivery_drain(runtime: AgentRuntime, previous: object) -> bool:
    delivery = getattr(runtime, "_execution_report_delivery", None)
    if delivery is None:
        return False
    if not isinstance(previous, RuntimeCloseReport):
        return True
    if (
        previous.error is not None
        or previous.pending_execution_record_ids
        or not _all_runs_settled(runtime)
    ):
        return True
    has_local = getattr(delivery, "has_local_pending", None)
    return True if has_local is None else bool(has_local())


def _publish_worker_unavailable(runtime: AgentRuntime, failure: Exception) -> RuntimeCloseReport:
    # Submission may fail before a worker starts. Control retains that exact
    # failed Work for a later explicit input; public Close remains reviewable.
    report = replace(
        _public_progress(runtime),
        complete=False,
        error=StructuredError(
            "runtime.cleanup.worker_unavailable",
            "The original cleanup worker could not start.",
            source="runtime",
            retryable=True,
            details={"exception_type": type(failure).__name__},
        ),
    )
    runtime._control.publish_close_progress(report)
    return report


def _wait_for_close_settlement(
    runtime: AgentRuntime,
    completion: Future[None],
    wake: Event,
    deadline: float,
    *,
    wait_workers: bool,
) -> None:
    try:
        completion.result(timeout=max(0.0, deadline - monotonic()))
    except TimeoutError:
        return
    except Exception:
        # The actual Work Future retains the error; original resources remain in Control.
        pass
    if wait_workers:
        _wait_until_work_settled(runtime, wake, deadline)


def _wait_until_work_settled(runtime: AgentRuntime, wake: Event, deadline: float) -> None:
    while True:
        wake.clear()
        if not runtime._control.work.has_active_work():
            return
        remaining = deadline - monotonic()
        if remaining <= 0:
            return
        wake.wait(remaining)


def _request_runs_close(runtime: AgentRuntime) -> None:
    """An explicit Close input notifies each original Run cleanup once."""
    registrations = set(pending_registration_ids(runtime))
    for run_id in runtime._control.run_ids():
        local = runtime._control.find_snapshot(run_id)
        if local is None or local.cleanup_settled or run_id in registrations:
            continue
        if local.terminal is None:
            request_run_cleanup(
                runtime,
                run_id,
                candidate=RunResult(
                    run_id, "cancelled", output={"reason": "Runtime closed"}, completed_at=now_iso()
                ),
                reason="Runtime closed",
            )
        else:
            runtime._control.abandoned.retry_resource_closes(run_id)
            resume_run_cleanup(runtime, run_id)


def _public_progress(runtime: AgentRuntime) -> RuntimeCloseReport:
    """Read local projections only; a blocked storage read cannot block the close caller."""
    saved = runtime._control.close_progress()
    pending_registrations = pending_registration_ids(runtime)
    if not isinstance(saved, RuntimeCloseReport):
        saved = RuntimeCloseReport(
            runtime.runtime_instance_id,
            False,
            hasattr(runtime, "_device_resources")
            and runtime._device_resources.physical_initialization_started(),
            pending_run_ids=tuple(
                key
                for key in runtime._control.run_ids()
                if (local := runtime._control.find_snapshot(key)) is not None
                and not local.cleanup_settled
            ),
            pending_core_resources=("cleanup_evidence",),
            extension_resources=runtime._extension_resources.reports(),
            pending_registration_ids=pending_registrations,
        )
    elif saved.pending_registration_ids != pending_registrations:
        saved = replace(
            saved,
            complete=saved.complete and not pending_registrations,
            pending_registration_ids=pending_registrations,
        )
    if saved.complete and not runtime._work.close():
        return replace(saved, complete=False, pending_core_resources=("control_worker",))
    return saved


def advance_runtime_cleanup(runtime: AgentRuntime) -> None:
    """Take one finite step; actual owner exits and acknowledged originals fund later steps."""
    if not runtime._control.is_closing:
        return
    previous = runtime._control.close_progress()
    if isinstance(previous, RuntimeCloseReport) and previous.complete:
        return
    with runtime._diagnostics.stage(None, "runtime.close"):
        error: StructuredError | None = None
        try:
            _advance(runtime)
        except (RunEvidencePending, RunRevisionConflict):
            pass
        except Exception as failure:
            error = StructuredError(
                "runtime.cleanup.unconfirmed",
                "Original cleanup responsibility remains unresolved.",
                source="runtime",
                details={"exception_type": type(failure).__name__},
            )
        finally:
            _record_progress(runtime, error)


def _advance(runtime: AgentRuntime) -> None:
    if storage_cleanup_started(runtime):
        # This original seal follows final fact/report handoff. An admitted
        # reader may still block its closer, but cannot require evidence rereads.
        _close_storage_view(runtime, runtime._storage_extension_id)
        if (
            _storage_closed(runtime)
            and (diagnostics := getattr(runtime, "_diagnostics", None)) is not None
        ):
            diagnostics.close()
        return
    budget = cleanup_budget(runtime, runtime.runtime_instance_id)
    retire_finished_timers(runtime, runtime.runtime_instance_id)
    if hasattr(runtime, "_observation_delivery"):
        runtime._observation_delivery.close(
            remaining_s=max(
                0.0,
                (parse_iso(budget.deadline_at, "cleanup.deadline") - now()).total_seconds(),
            )
        )
    # A stopped execution may still own its original final reporter. Physical
    # Close can produce that final source, so it must precede full Run cleanup.
    if hasattr(runtime, "_device_resources"):
        pool = runtime._device_resources
        targets = _physical_cleanup_targets(runtime)
        if targets:
            if targets == frozenset(pool.device_ids):
                pool.close()
            elif not budget.deadline_delivered and now_iso() < budget.deadline_at:
                pool.close(device_ids=targets)
            pool.join_cleanup(monotonic())
            pool.transports.abandon_expired(
                runtime._scene_profile.cleanup_grace_timeout_s,
                partial(resume_run_cleanup, runtime, runtime.runtime_instance_id),
            )
    if hasattr(runtime, "_pending_runtime_commit"):
        if not _resolve_pending_runtime_commit_for_close(runtime):
            return
    publish_saved_runtime_reply(runtime)
    if pending_registration_ids(runtime):
        return
    # A real result/physical-drain event notifies the corresponding Run owners;
    # this observer never turns an unfinished pass into a polling loop.
    if any(
        local is not None and not local.cleanup_settled
        for key in runtime._control.run_ids()
        for local in (runtime._control.find_snapshot(key),)
    ):
        return
    if runtime._control.run_ids():
        _sync_pending_hook_credits(runtime)
        # Last actual readers/workers still owe whole-tree retirement. Their
        # exit must verify canonical cleanup while storage remains usable.
        return
    if hasattr(runtime, "_dispatcher") and not runtime._dispatcher.closed:
        runtime._dispatcher.close(timeout_s=runtime._scene_profile.cleanup_grace_timeout_s)
    if not runtime._control.runtime_cleanup_ready():
        return
    if hasattr(runtime, "_device_resources"):
        pool = runtime._device_resources
        if (
            pool.active_cleanup_device_ids()
            or any(not item.settled for item in pool.cleanup_reports())
            or pool.transports.pending()
        ):
            return
    if hasattr(runtime, "_observation_delivery"):
        delivery = runtime._observation_delivery
        if delivery.pending():
            if (
                runtime._control.claim_budget_attempt(
                    runtime.runtime_instance_id, "cleanup", now=now_iso()
                )
                is not None
            ):
                delivery.drain(
                    max(
                        0.0,
                        min(
                            0.05,
                            (
                                parse_iso(budget.deadline_at, "cleanup.deadline") - now()
                            ).total_seconds(),
                        ),
                    )
                )
        if delivery.pending() or delivery.is_running():
            return
    _close_services(runtime)


def _resolve_pending_runtime_commit_for_close(runtime: AgentRuntime) -> bool:
    """Resolve pending runtime commit during close, arming grace when it stays unresolved."""
    try:
        resolved = resolve_runtime_commit(runtime)
    except Exception:
        if runtime._pending_runtime_commit is not None:
            runtime._control.abandoned.start_grace(
                runtime.runtime_instance_id,
                runtime._scene_profile.cleanup_grace_timeout_s,
                partial(resume_run_cleanup, runtime, runtime.runtime_instance_id),
            )
        raise
    if not resolved and runtime._pending_runtime_commit is not None:
        runtime._control.abandoned.start_grace(
            runtime.runtime_instance_id,
            runtime._scene_profile.cleanup_grace_timeout_s,
            partial(resume_run_cleanup, runtime, runtime.runtime_instance_id),
        )
    return resolved


def _sync_pending_hook_credits(runtime: AgentRuntime) -> None:
    hooks = getattr(runtime, "_hooks", None)
    if hooks is None:
        return
    for root_id in hooks.state.clocks.pending_roots():
        hooks.clocks.sync(root_id)


def _physical_cleanup_targets(runtime: AgentRuntime) -> frozenset[str]:
    """Start an original binding Close as soon as construction has returned."""
    if runtime._control.resources.constructions():
        return frozenset()
    return frozenset(runtime._device_resources.device_ids)


def _close_services(runtime: AgentRuntime) -> None:
    """Release ordinary resources, hand off final evidence, then report service and storage."""
    if not runtime._control.incoming.seal_anomaly_ingress():
        return
    resources, owner = runtime._extension_resources, runtime._runtime_resource_owner
    storage_id = getattr(runtime, "_storage_extension_id", None)
    reporters = frozenset(
        item.registered.manifest.id
        for item in runtime._resolved_extensions
        if item.registered.manifest.type == "execution_records"
    )
    other = frozenset(
        item.extension_id
        for item in resources.reports(owner)
        if item.extension_id not in reporters and item.extension_id != storage_id
    )
    resources.defer_held_runtime_resources(owner, other)
    resources.close(owner, extension_ids=other)
    if any(
        item.status != "closed" for item in resources.reports(owner) if item.extension_id in other
    ):
        return
    report_delivery = getattr(runtime, "_execution_report_delivery", None)
    registration = getattr(runtime, "_runtime_registration_result", None)
    if (
        runtime._control.close_scope == "scene"
        and report_delivery is not None
        and registration is not None
        and registration.status != "rejected"
    ):
        devices = (
            runtime._device_resources.cleanup_reports()
            if hasattr(runtime, "_device_resources")
            else ()
        )
        if not report_delivery.store_scene_cleanup(devices, final=True):
            return
    if getattr(runtime, "_pending_runtime_commit", None) is not None:
        return
    messages = getattr(runtime, "_run_message_pump", None)
    if messages is not None and not messages.seal(
        timeout_s=min(1.0, runtime._scene_profile.call_timeout_s)
    ):
        return
    if hasattr(runtime, "_state_port") and not runtime._state_port._writer.seal():
        return
    if report_delivery is not None and not report_delivery.seal_delivery_pump():
        return
    resources.defer_held_runtime_resources(owner, reporters)
    resources.close(owner, extension_ids=reporters)
    if any(
        item.status != "closed"
        for item in resources.reports(owner)
        if item.extension_id != storage_id
    ):
        return
    if (hooks := getattr(runtime, "_hooks", None)) is not None:
        hooks.close()
    if not cancel_budget_timers(runtime, runtime.runtime_instance_id):
        return
    if not runtime._control.work.seal_recovery_storage(
        resume_cleanup_scope=runtime.runtime_instance_id
    ):
        return
    if storage_id is not None:
        _close_storage_view(runtime, storage_id)
        if any(
            item.extension_id == storage_id and item.status != "closed"
            for item in resources.reports(owner)
        ):
            return
    if (diagnostics := getattr(runtime, "_diagnostics", None)) is not None:
        diagnostics.close()


def _pending_storage_reports(
    runtime: AgentRuntime, storage_id: str
) -> tuple[ExtensionResourceReport, ...]:
    registry, owner = runtime._extension_resources, runtime._runtime_resource_owner
    return tuple(
        item
        for item in registry.reports(owner)
        if item.extension_id == storage_id and item.status != "closed"
    )


def _close_storage_view(runtime: AgentRuntime, storage_id: str) -> None:
    """Release the adopted view after sealing, retaining any real late native close."""
    registry, owner = runtime._extension_resources, runtime._runtime_resource_owner
    ids = frozenset({storage_id})
    registry.defer_held_runtime_resources(owner, ids)
    if not _pending_storage_reports(runtime, storage_id):
        return
    scope, grace = runtime.runtime_instance_id, runtime._scene_profile.cleanup_grace_timeout_s
    abandoned = runtime._control.abandoned
    wake = partial(resume_run_cleanup, runtime, scope)
    abandoned.start_grace(scope, grace, wake)
    candidates = registry.close_candidates(owner, ids)
    close_action = partial(registry.close, owner, extension_ids=ids)
    task = abandoned.run_task(scope, "storage-close", close_action, wake, version=repr(candidates))
    if any(user_count > 0 for _, _, user_count, _ in candidates):
        return
    if not abandoned.close_grace_expired(scope, "storage-close:eligible", grace, wake):
        return
    current_pending = _pending_storage_reports(runtime, storage_id)
    if not current_pending or (
        task.done()
        and not any(
            item.status == "failed" or item.latest_error is not None for item in current_pending
        )
    ):
        return
    registry.abandon(owner, ids)
    abandoned.detach_task(scope, "storage-close")
    if not _pending_storage_reports(runtime, storage_id):
        get_structured_logger(__name__).warning(
            "Storage view cleanup exceeded its grace interval.",
            extra=structured_log_extra(runtime_instance_id=scope, extension_id=storage_id),
        )


def _storage_closed(runtime: AgentRuntime) -> bool:
    storage_id = getattr(runtime, "_storage_extension_id", None)
    reports = tuple(
        item
        for item in runtime._extension_resources.reports(runtime._runtime_resource_owner)
        if item.extension_id == storage_id
    )
    return all(item.status == "closed" for item in reports)


def storage_cleanup_started(runtime: AgentRuntime) -> bool:
    """Read the adopted storage's final seal, claimed only after canonical handoff."""
    storage_id = getattr(runtime, "_storage_resource_id", None)
    return any(
        item.resource_id == storage_id and item.sealed
        for item in runtime._control.resources.snapshot()
    )


def _record_progress(runtime: AgentRuntime, error: StructuredError | None) -> None:
    """Read bounded report backlog on the cleanup worker, then project actual owners."""
    pending_reports: tuple[str, ...] = ()
    resources = runtime._extension_resources.reports()
    pending_runs = tuple(
        key
        for key in runtime._control.run_ids()
        for local in (runtime._control.find_snapshot(key),)
        if local is not None and not local.cleanup_settled
    )
    pending_operations = tuple(
        dict.fromkeys(
            item.request.operation_id
            for item in runtime._control.calls.invocations()
            if item.request.operation_id is not None
        )
    )
    pending_core = tuple(
        f"construction:{item.ticket.construction_id}"
        for item in runtime._control.resources.constructions()
    )
    pending_core += tuple(
        f"resource:{item.resource_id}"
        for item in runtime._control.resources.snapshot()
        if not item.closed
    )
    pending_runtime = getattr(runtime, "_pending_runtime_commit", None)
    if pending_runtime is not None:
        pending_core += (f"storage:{pending_runtime.request.commit_id}",)
    if runtime._control.resources.resource_uses():
        pending_core += ("resource_users",)
    pending_registrations = pending_registration_ids(runtime)
    delivery = getattr(runtime, "_observation_delivery", None)
    observations = delivery.pending() if delivery is not None else ()
    if delivery is not None and delivery.is_running():
        pending_core += ("observation_sender",)
    devices = (
        runtime._device_resources.cleanup_reports() if hasattr(runtime, "_device_resources") else ()
    )
    if (
        hasattr(runtime, "_device_resources")
        and runtime._device_resources.active_cleanup_device_ids()
    ):
        pending_core += ("device_cleanup_workers",)
    if error is not None:
        pending_core += ("cleanup_evidence",)
    complete = RuntimeCloseReport.derive_complete(
        pending_run_ids=pending_runs,
        pending_operation_ids=pending_operations,
        pending_core_resources=pending_core,
        devices=devices,
        extension_resources=resources,
        pending_observation_ids=tuple(item.event_id for item in observations),
        pending_registration_ids=pending_registrations,
        pending_execution_record_ids=pending_reports,
    )
    progress = RuntimeCloseReport(
        runtime.runtime_instance_id,
        complete,
        hasattr(runtime, "_device_resources")
        and runtime._device_resources.physical_initialization_started(),
        pending_run_ids=pending_runs,
        pending_operation_ids=pending_operations,
        pending_core_resources=pending_core,
        devices=devices,
        error=error,
        delivery_errors=delivery.delivery_errors() if delivery is not None else (),
        extension_resources=resources,
        pending_observation_ids=tuple(item.event_id for item in observations),
        pending_registration_ids=pending_registrations,
        pending_execution_record_ids=pending_reports,
    )
    previous = runtime._control.close_progress()
    runtime._control.publish_close_progress(progress)
    if complete:
        runtime._control.abandoned.retire(runtime.runtime_instance_id)
    if progress != previous:
        runtime._notify_close_progress()
    registration = getattr(runtime, "_runtime_registration_result", None)
    if (
        runtime._control.close_scope == "scene"
        and devices
        and not complete
        and not storage_cleanup_started(runtime)
        and registration is not None
        and registration.status == "confirmed"
        and hasattr(runtime, "_execution_report_delivery")
    ):
        runtime._execution_report_delivery.store_scene_cleanup(devices, final=False)
