"""Route real owner exits and restored queue capacity to existing Control responsibilities."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING

from lagrange_os.runtime.contracts.close_report import RuntimeCloseReport
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control.work import WorkKind, WorkTicket
from lagrange_os.runtime.execution_records.runtime_registration import advance_runtime_registration
from lagrange_os.runtime.runs.cleanup import resume_run_cleanup
from lagrange_os.runtime.runs.retirement import (
    retire_closed_anomalies,
    retire_completed_tree,
    retire_settled_subtree_chain,
)
from lagrange_os.runtime.storage import StorageError

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime

_RECOVERABLE_FENCE_REASONS = frozenset({"scope", "anomaly", "operation"})


def input_settled(runtime: AgentRuntime, run_id: str | None) -> None:
    """Resume original planning, recovery and cleanup after their fact dependency settles."""
    if not hasattr(runtime, "_dispatcher"):
        return
    try:
        local = runtime._control.find_snapshot(run_id) if run_id is not None else None
        if local is not None and runtime._control.hooks is not None:
            assert runtime._hooks is not None
            runtime._hooks.clocks.sync(local.root_run_id)
        if local is not None and runtime._recovery.needs_reconciliation(local.root_run_id):
            # This actual ACK may unblock original branch ending or invalidate
            # an invocation's earlier release proof. Their existing owners recheck.
            with suppress(BufferError):
                runtime._recovery.submit(local.root_run_id)
        _resume_fence_recovery(runtime, include_bound=local is None)
        for waiting in runtime._control.ready_progressions_after_input(run_id):
            runtime._dispatcher._submit_followup(waiting)
    finally:
        if run_id is not None:
            # An ending candidate can be waiting for this Run's original commit.
            # Cleanup progress records do not fund another resource-close attempt.
            local = runtime._control.find_snapshot(run_id)
            if local is not None and local.cleanup_settled:
                retire_settled_subtree_chain(runtime, run_id)
            elif local is not None and local.ending_requested:
                resume_run_cleanup(runtime, run_id)


def _resume_fence_recovery(runtime: AgentRuntime, *, include_bound: bool) -> None:
    control = runtime._control
    scopes: set[str] = set()
    for lease in control.devices.device_snapshots():
        if _RECOVERABLE_FENCE_REASONS.isdisjoint(lease.fence_reasons):
            continue
        if lease.run_id is None:
            # The unbound proof includes every live Run writer.
            scopes.add(runtime.runtime_instance_id)
        elif include_bound and (owner := control.find_snapshot(lease.run_id)) is not None:
            # Runtime writes and retired evidence can affect a bound tree outside local lineage.
            scopes.add(owner.root_run_id)
    for scope in scopes:
        with suppress(BufferError):
            runtime._recovery.submit(scope)


def progression_released(runtime: AgentRuntime, run_id: str) -> None:
    """Hand off the real outer worker exit after its final Harness fact writes."""
    try:
        local = runtime._control.find_snapshot(run_id)
        root = runtime._control.find_snapshot(local.root_run_id) if local is not None else None
        if root is not None and root.recovery_blocked and not root.closing:
            runtime._recovery.submit(root.run_id)
    finally:
        resume_run_cleanup(runtime, run_id)


def worker_exited(runtime: AgentRuntime, ticket: WorkTicket) -> None:
    """Advance existing duties, then signal actual exit without rescheduling unchanged work."""
    progress = runtime._control.close_progress()
    if isinstance(progress, RuntimeCloseReport) and progress.complete:
        runtime._work.close()
        runtime._notify_close_progress()
        return
    try:
        _resume_after_worker_exit(runtime, ticket)
    finally:
        progress = runtime._control.close_progress()
        if isinstance(progress, RuntimeCloseReport) and progress.complete:
            runtime._work.close()
            runtime._notify_close_progress()
        elif ticket.kind != "cleanup":
            runtime._notify_close_progress()


def _resume_after_worker_exit(runtime: AgentRuntime, ticket: WorkTicket) -> None:
    """A completed dependency may advance cleanup; a cleanup pass cannot notify itself."""
    if ticket.kind == "start" and (local := runtime._control.find_snapshot(ticket.scope_id)):
        if local.ending_requested or local.terminal_committed:
            runtime._control.work.forget_failed(ticket)
    if ticket.kind == "cleanup" and ticket.scope_id == runtime.runtime_instance_id:
        if _retire_live_root_trees(runtime):
            # Only a newly completed retirement funds the next finite pass.
            # An unchanged cleanup result never schedules itself.
            runtime._work.submit("cleanup", runtime.runtime_instance_id)
        return
    if runtime._control.is_closing:
        from lagrange_os.runtime.runs.shutdown import _storage_closed, storage_cleanup_started

        if storage_cleanup_started(runtime):
            if not _storage_closed(runtime):
                runtime._work.submit("cleanup", runtime.runtime_instance_id)
            return
    if ticket.kind == "recovery" and runtime._control.work.claim_recovery_storage():
        retire_closed_anomalies(runtime)
    if ticket.owner_scope == runtime.runtime_instance_id:
        _retire_live_root_trees(runtime)
    if ticket.owner_scope in runtime._control.run_ids() and not retire_completed_tree(
        runtime, ticket.owner_scope
    ):
        if (
            not retire_settled_subtree_chain(runtime, ticket.owner_scope)
            and ticket.kind != "cleanup"
        ):
            resume_run_cleanup(runtime, ticket.owner_scope)
    if runtime._control.is_closing:
        runtime._work.submit("cleanup", runtime.runtime_instance_id)


def _retire_live_root_trees(runtime: AgentRuntime) -> bool:
    retired = False
    for run_id in runtime._control.run_ids():
        local = runtime._control.find_snapshot(run_id)
        if local is not None and local.root_run_id == run_id:
            retired = bool(retire_completed_tree(runtime, run_id)) or retired
    return retired


def capacity_released(runtime: AgentRuntime, kind: WorkKind) -> None:
    """Retry admission only after an actual full queue releases capacity, never on a timer."""
    try:
        if kind == "stop":
            from lagrange_os.runtime.operations.cancellation import request_stop

            for item in runtime._control.calls.invocations():
                if item.sealed:
                    request_stop(
                        runtime,
                        item.ticket.run_id,
                        reason="Original Stop regained worker capacity",
                        recovery_generation=item.ticket.generation,
                    )
            return
        if kind in {"query", "verification", "recovery"}:
            if kind == "recovery":
                _resume_fence_recovery(runtime, include_bound=False)
            for run_id in runtime._control.run_ids():
                local = runtime._control.find_snapshot(run_id)
                if (
                    local is not None
                    and local.root_run_id == run_id
                    and runtime._recovery.needs_reconciliation(run_id)
                ):
                    runtime._recovery.submit(run_id)
            return
        if kind == "start":
            from lagrange_os.runtime.runs.registration import pending_registration_ids

            for run_id in pending_registration_ids(runtime):
                runtime._resume_start(run_id)
            return
        if kind == "delivery":
            runtime._execution_report_delivery.notify()
            return
        if kind == "cleanup":
            for run_id in runtime._control.run_ids():
                resume_run_cleanup(runtime, run_id)
            if runtime._control.is_closing:
                runtime._work.submit("cleanup", runtime.runtime_instance_id)
    except BufferError:
        return  # The actual new capacity rejection retains the purpose's pressure marker.


def _advance_runtime_start(runtime: AgentRuntime) -> None:
    scope_id = runtime.runtime_instance_id
    try:
        advance_runtime_registration(runtime)
    except StorageError as conflict:
        if conflict.code != "revision_conflict":
            raise
        # A definitive CAS rejection funds a fresh attempt with the same returned reply.
        runtime._work.submit("start", scope_id)
    except RuntimeContractError as unresolved:
        if unresolved.code != "runtime.storage.commit_unconfirmed":
            raise
        runtime._execution_report_delivery.retry_runtime_registration()


def advance_start(runtime: AgentRuntime, scope_id: str) -> None:
    """Runtime registration and Run intake each retain their original independent scope owner."""
    if scope_id == runtime.runtime_instance_id:
        _advance_runtime_start(runtime)
        return
    from lagrange_os.runtime.runs.start import advance_start as advance_run_start

    advance_run_start(runtime, scope_id)
