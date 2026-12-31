"""Finite cleanup passes driven by actual returns, evidence commits and one expiry input."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future, TimeoutError
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from functools import partial
from typing import TYPE_CHECKING

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.errors import StructuredError
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.common.time import format_iso, now, now_iso, parse_iso
from lagrange_os.extensions.interfaces import ExtensionResourceOwner
from lagrange_os.harness.operations.contracts import OperationRecord, OperationTransition
from lagrange_os.harness.session.facts import (
    ApplyOperationTransition,
    RunChange,
    RunChanges,
    RunFactSlice,
    SetMetadata,
)
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunHandle, RunResult
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.session.state_port import (
    RunEvidencePending,
    RunRevisionConflict,
)
from lagrange_os.runtime.contracts.close_report import RuntimeCloseReport
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control import ControlSnapshot, DeadlineExpiry
from lagrange_os.runtime.control.incoming import ControlBudget
from lagrange_os.runtime.operations.cancellation import request_stop
from lagrange_os.runtime.runs.state.reads import completed_cleanup
from lagrange_os.runtime.runs.terminal import (
    TerminalRequest,
    advance_terminal,
    pending_child_ids,
    retain_terminal_request,
    run_cleanup_complete,
    run_execution_facts,
)
from lagrange_os.runtime.runs.wake import (
    cancel_budget_timers,
    cancel_timers,
    detach_timers,
    ensure_budget_deadline,
    pending_budget_timer_ids,
    retire_finished_timers,
)

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


_LOGGER = get_structured_logger(__name__)


def cleanup_budget(runtime: AgentRuntime, scope_id: str) -> ControlBudget:
    """Fix the original close upper bound, tightening it by every already-closing ancestor."""
    sampled = now()
    deadline = sampled + timedelta(seconds=runtime._scene_profile.recovery_timeout_s)
    ancestor: str | None = scope_id
    while ancestor is not None and ancestor != runtime.runtime_instance_id:
        previous = runtime._control.read_budget(ancestor, "cleanup")
        if previous is not None:
            deadline = min(deadline, parse_iso(previous.deadline_at, "cleanup.deadline"))
        ancestor = runtime._control.parent_run_id(ancestor)
    outer = runtime._control.read_budget(runtime.runtime_instance_id, "cleanup")
    if outer is not None:
        deadline = min(deadline, parse_iso(outer.deadline_at, "runtime.cleanup.deadline"))
    previous = runtime._control.read_budget(scope_id, "cleanup")
    started_at = previous.started_at if previous is not None else format_iso(sampled)
    # A newly discovered child duty may already inherit an expired upper bound.
    started_at = min(started_at, format_iso(deadline))
    budget = runtime._control.reserve_budget(
        scope_id,
        "cleanup",
        started_at=started_at,
        deadline_at=format_iso(deadline),
        attempt_limit=runtime._scene_profile.max_control_calls,
    )
    ensure_budget_deadline(runtime, budget)
    return budget


def request_run_cleanup(
    runtime: AgentRuntime,
    run_id: str,
    *,
    candidate: RunResult,
    reason: str | None,
    finish_state: RunState | None = None,
    advance: bool = True,
    expected_generation: int | None = None,
    deadline: DeadlineExpiry | None = None,
) -> Future[None]:
    """Accept an original ending input and notify one pass without waiting for storage or
    providers.
    """
    original = retain_terminal_request(
        runtime,
        run_id,
        candidate=candidate,
        reason=reason,
        finish_state=finish_state,
        expected_generation=expected_generation,
        deadline=deadline,
    )
    if original is None:
        done: Future[None] = Future()
        done.set_result(None)
        return done
    if candidate.status != "succeeded":
        request_stop(runtime, run_id, reason=reason)
        cleanup_budget(runtime, run_id)
    if advance:
        return start_run_cleanup(runtime, run_id)
    done = Future()
    done.set_result(None)
    return done


def start_run_cleanup(runtime: AgentRuntime, run_id: str) -> Future[None]:
    """Notify an independent finite cleanup worker; its Future describes this pass only."""
    runtime._control.abandoned.notify_terminal_input(run_id)
    return runtime._work.submit("cleanup", run_id)


def resume_run_cleanup(runtime: AgentRuntime, run_id: str) -> None:
    """Notify an actual return without starting cleanup for an ordinary active Run."""
    if run_id == runtime.runtime_instance_id:
        progress = runtime._control.close_progress()
        if runtime._control.is_closing and not (
            isinstance(progress, RuntimeCloseReport) and progress.complete
        ):
            runtime._work.submit("cleanup", run_id)
        return
    local = runtime._control.find_snapshot(run_id)
    if local is None or local.cleanup_settled:
        return
    if local.closing or local.terminal is not None or local.ending_requested:
        start_run_cleanup(runtime, run_id)


def advance_run_cleanup(runtime: AgentRuntime, scope_id: str) -> None:
    """Perform available work once; no periodic query, owner deletion or synthetic stop."""
    try:
        _advance_cleanup(runtime, scope_id)
    except (KeyError, RuntimeContractError) as error:
        # A force release can retire the original after this worker entered.
        # Both direct Control lookup and reading unsettled history can then fail.
        missing = (
            error.args == (scope_id,)
            if isinstance(error, KeyError)
            else error.code == "runtime.run.not_live"
        )
        if (
            not missing
            or scope_id == runtime.runtime_instance_id
            or runtime._control.find_snapshot(scope_id) is not None
        ):
            raise
    except RunRevisionConflict:
        # The winning fact commit may have notified before this rejected pass
        # exited. Carry that actual version change into the same cleanup owner;
        # terminal runs no longer have a business progression to resume it.
        start_run_cleanup(runtime, scope_id)
    except RunEvidencePending:
        # Unknown submissions retain their originals. Only confirmation or an
        # actual owner exit can fund another pass; uncertainty is not progress.
        return


def _advance_cleanup(runtime: AgentRuntime, scope_id: str) -> None:
    if scope_id == runtime.runtime_instance_id:
        from lagrange_os.runtime.runs.shutdown import advance_runtime_cleanup

        advance_runtime_cleanup(runtime)
        return
    run_id = scope_id
    local = runtime._control.find_snapshot(run_id)
    if local is None or local.cleanup_settled:
        return
    if runtime._control.hooks is not None:
        assert runtime._hooks is not None
        runtime._hooks.reap(local.root_run_id)
    retire_finished_timers(runtime, run_id)
    from lagrange_os.runtime.operations.status_updates import settle_actual_invocations

    settle_actual_invocations(runtime, run_id)
    wake = partial(resume_run_cleanup, runtime, run_id)
    original = runtime._control.end_request(run_id)
    if not local.terminal_committed:
        if not isinstance(original, TerminalRequest):
            return
        if local.root_run_id == run_id and local.terminal is None and not local.execution_admitted:
            from lagrange_os.runtime.runs.registration import retry_pending_registration

            if retry_pending_registration(runtime, run_id):
                return
        local = runtime._control.snapshot(
            run_id, on_input_settled=partial(resume_run_cleanup, runtime)
        )
        # Later inputs can delay a new decision, never confirmation of the reserved one.
        if local.terminal is not None or not local.unflushed_local_guards:
            _submit_cleanup_write(
                runtime, run_id, "terminal", partial(advance_terminal, runtime, run_id)
            )
        expired = runtime._control.abandoned.terminal_write_expired(run_id)
        if original.result.status == "succeeded" and not expired:
            return

    cleanup_budget(runtime, run_id)
    runtime._control.cutoff(
        run_id, kind="close", reason="Run cleanup", event_id=f"cleanup:{run_id}"
    )
    runtime._control.abandoned.start_grace(
        run_id, runtime._scene_profile.cleanup_grace_timeout_s, wake
    )
    cancel_timers(runtime, run_id)
    request_stop(runtime, run_id, reason="Run cleanup")
    _request_child_cleanup(runtime, run_id)
    if not local.terminal_committed:
        if expired:
            cancel_budget_timers(runtime, run_id)
        return

    unresolved = runtime._state_port.read_unresolved_operations(run_id)
    proof = run_execution_facts(
        runtime,
        run_id,
        on_input_settled=partial(resume_run_cleanup, runtime),
    )
    facts = runtime._state_port.read_facts(run_id)
    software_wait = _advance_software(runtime, run_id, proof, facts.header.iteration_index)
    if proof["children_closed"]:
        _settle_resources(runtime, run_id)
    if not run_cleanup_complete(runtime, run_id, facts=facts):
        write = _prepare_cleanup_write(runtime, proof, software_wait, facts, unresolved)
        if write is not None:
            _submit_cleanup_write(runtime, run_id, "cleanup", write)
        return
    _confirm_cleanup(runtime, run_id)


def _confirm_cleanup(runtime: AgentRuntime, run_id: str) -> None:
    physical = runtime._state_port.physical_evidence((run_id,))
    if physical is None:
        return
    stamp, ((_, revision),) = physical
    if runtime._state_port._writer.use_idle_proof(
        stamp, partial(runtime._control.confirm_cleanup, run_id, source_revision=revision)
    ):
        parent_id = runtime._control.parent_run_id(run_id)
        if parent_id is not None:
            resume_run_cleanup(runtime, parent_id)
        if runtime._control.is_closing:
            runtime._work.submit("cleanup", runtime.runtime_instance_id)


def _request_child_cleanup(runtime: AgentRuntime, run_id: str) -> None:
    for child_id in runtime._control.child_run_ids(run_id):
        local = runtime._control.find_snapshot(child_id)
        if local is None or local.terminal_committed:
            continue
        request_run_cleanup(
            runtime,
            child_id,
            candidate=RunResult(
                child_id, "cancelled", output={"reason": "ancestor ended"}, completed_at=now_iso()
            ),
            reason="ancestor ended",
        )


def _terminal_feedback(runtime: AgentRuntime, run_id: str, generation: int) -> None:
    from lagrange_os.harness.kernel.proposal_feedback import deliver_loop_feedback
    from lagrange_os.harness.kernel.proposal_stage import finalize_ended_proposal

    def permitted() -> bool:
        local = runtime._control.find_snapshot(run_id)
        return (
            local is not None
            and local.generation == generation
            and not local.cleanup_settled
            and not runtime._control.abandoned.expired(run_id)
        )

    def confirm(changes: RunChanges) -> None:
        def adopt() -> None:
            if permitted():
                runtime._state_port.apply(run_id, changes)

        if permitted():
            runtime._state_port._writer.call(run_id, adopt)

    components = runtime._components.get(run_id)
    if components is not None and permitted():

        def finalize() -> str | None:
            return finalize_ended_proposal(components, run_id) if permitted() else None

        iteration_id = runtime._state_port._writer.call(run_id, finalize)
        if iteration_id is not None and permitted():
            deliver_loop_feedback(
                components, run_id, settled=True, iteration_hint=iteration_id, confirm=confirm
            )


def _advance_software(
    runtime: AgentRuntime, run_id: str, proof: dict[str, bool], iteration: int
) -> str | None:
    control = runtime._control
    abandoned = control.abandoned
    expired = abandoned.expired(run_id)
    wake = partial(resume_run_cleanup, runtime, run_id)
    local = control.snapshot(run_id)
    if expired:
        for item in control.calls.invocations(run_id):
            if item.ticket.run_id != run_id or item.request.device_id is not None:
                continue
            with ExitStack() as release_workers:
                if not abandoned.detach_invocation(item.ticket, release_workers):
                    continue
                if item.request.kind == "verification":
                    from lagrange_os.runtime.operations.invocations import InvocationOwner

                    native = item.request.control_handle
                    assert isinstance(native, InvocationOwner) and native.operation is not None
                    control.work.detach_call(
                        "verification", native.operation.target_id, release_workers
                    )
            abandoned.degraded(run_id, "software_invocation", item.ticket.call_id, "grace_expired")
        for use in control.resources.resource_uses(run_id):
            if use.run_id == run_id and use.purpose == "software":
                abandoned.detach_use(use)
        detach_timers(runtime, run_id)
        if local.progression is not None:
            runtime._dispatcher.detach(local.progression, runtime._require_run(run_id))
            abandoned.degraded(
                run_id, "software_invocation", f"{run_id}:progression", "grace_expired"
            )
    if local.progression is not None and not expired:
        return "progression"
    if not _advance_feedback(runtime, local, iteration, expired, wake):
        return "feedback"
    if not _advance_extension_closes(runtime, run_id, proof, wake):
        return "extension_close" if proof["children_closed"] else "children"
    return None


def _advance_feedback(
    runtime: AgentRuntime,
    local: ControlSnapshot,
    iteration: int,
    expired: bool,
    wake: Callable[[], None],
) -> bool:
    run_id = local.run_id
    abandoned = runtime._control.abandoned
    feedback = abandoned.task(run_id, "feedback")
    if feedback is None:
        if not iteration:
            return True
        components = runtime._components.get(run_id)
        if components is None:
            return True
        if getattr(components.agent_loop, "on_proposal_feedback", None) is None:
            # Even without a listener, a model return racing cancellation needs a disposition.
            record = runtime._state_port.read_proposal(run_id, f"iteration_{iteration}")
            if record is None or record.status != "planning":
                return True
        feedback = abandoned.run_task(
            run_id, "feedback", partial(_terminal_feedback, runtime, run_id, local.generation), wake
        )
    if not feedback.done():
        if not expired:
            return False
        abandoned.degraded(run_id, "loop_feedback", run_id, "grace_expired")
        abandoned.detach_task(run_id, "feedback")
    elif not feedback.cancelled() and feedback.exception() is not None:
        abandoned.degraded(run_id, "loop_feedback", run_id, "callback_failed")
    return True


def _advance_extension_closes(
    runtime: AgentRuntime,
    run_id: str,
    proof: dict[str, bool],
    wake: Callable[[], None],
) -> bool:
    if not proof["children_closed"]:
        return False
    owner = ExtensionResourceOwner("run", run_id)
    open_ids = frozenset(
        report.extension_id
        for report in runtime._extension_resources.reports(owner)
        if report.status != "closed"
    )
    return _advance_extension_close(runtime, owner, "close:ordinary", open_ids, wake)


def _advance_extension_close(
    runtime: AgentRuntime,
    owner: ExtensionResourceOwner,
    key: str,
    ids: frozenset[str],
    wake: Callable[[], None],
) -> bool:
    if not ids:
        return True
    registry = runtime._extension_resources
    abandoned = runtime._control.abandoned
    if abandoned.close_grace_expired(
        owner.owner_id, key, runtime._scene_profile.cleanup_grace_timeout_s, wake
    ):
        registry.abandon(owner, ids)
        abandoned.detach_task(owner.owner_id, key)
        return True
    task = abandoned.run_task(
        owner.owner_id,
        key,
        partial(registry.close, owner, extension_ids=ids),
        wake,
        version=repr(registry.close_candidates(owner, ids)),
    )
    return task.done()


def _settle_resources(runtime: AgentRuntime, run_id: str) -> None:
    components = runtime._components.get(run_id)
    if components is not None and components.runtime_device_bridge is not None:
        from lagrange_os.runtime.recovery.fences import release_unbound_device_fences

        components.runtime_device_bridge.close()
        release_unbound_device_fences(runtime, run_cleanup=True)
    owner = ExtensionResourceOwner("run", run_id)
    if runtime._extension_resources.settled(owner) and cancel_budget_timers(runtime, run_id):
        runtime._extension_resources.release(owner)


def _submit_cleanup_write(
    runtime: AgentRuntime, run_id: str, name: str, write: Callable[[], bool]
) -> None:
    def submit() -> Future[bool]:
        def commit() -> bool:
            try:
                return write()
            except RunRevisionConflict:
                return True  # Re-read the independently committed revision on the next pass.

        return runtime._state_port._writer.submit(run_id, commit, notify_idle=False)

    runtime._control.abandoned.submit_write(
        run_id, name, submit, partial(resume_run_cleanup, runtime, run_id)
    )


_Blocker = tuple[str, str, str]  # kind, owner, identity


def _local_blockers(runtime: AgentRuntime, local: ControlSnapshot) -> set[_Blocker]:
    run_id = local.run_id
    pending = {
        (kind, owner, key)
        for kind, items in (
            ("construction", local.construction_owners),
            ("dispatch", local.dispatch_owners),
            ("pending_control", local.pending_control_owners),
            ("invocation", local.invocation_owners),
        )
        for owner, key in items
    }
    for scope in local.input_guard_owners:
        owner = scope or runtime.runtime_instance_id
        pending.add(("input_guard", owner, owner))
    if local.progression:
        pending.add(("progression", run_id, str(local.progression.token)))
    for use in runtime._control.resources.resource_uses(run_id):
        if use.purpose != "query":
            pending.update(
                ("resource_use", use.run_id or run_id, key)
                for key in use.resource_ids or (str(use.token),)
            )
    pending.update(
        ("budget_timer", run_id, key) for key in pending_budget_timer_ids(runtime, run_id)
    )
    pending.update(
        ("extension_resource", item.extension_id, item.resource_id)
        for item in runtime._extension_resources.reports(ExtensionResourceOwner("run", run_id))
        if item.status != "closed"
    )
    components = runtime._components.get(run_id)
    bridge = components.runtime_device_bridge if components else None
    if bridge is not None and not bridge.usage_closed():
        devices = {
            lease.device_id
            for lease in runtime._control.devices.device_snapshots()
            if (lease.run_id if local.root_run_id == run_id else lease.branch_run_id) == run_id
        }
        pending.update(("bridge_usage", run_id, key) for key in devices or {run_id})
    return pending


def _prepare_cleanup_write(
    runtime: AgentRuntime,
    proof: dict[str, bool],
    software_wait: str | None,
    facts: RunFactSlice,
    records: tuple[OperationRecord, ...],
) -> Callable[[], bool] | None:
    if facts.header.status not in TERMINAL_RUN_STATUSES:
        return None
    run_id = facts.header.run_id
    previous = facts.header.metadata.get("cleanup")
    if completed_cleanup(previous):
        return None
    changes: list[RunChange] = []
    abandoned = runtime._control.abandoned
    local = runtime._control.snapshot(run_id)
    blockers = _local_blockers(runtime, local)
    children = set() if proof["children_closed"] else pending_child_ids(runtime, run_id)
    if not proof["children_closed"]:
        blockers.update(("children", run_id, key) for key in children or {run_id})
    if software_wait and not any(kind == software_wait for kind, _, _ in blockers):
        blockers.add((software_wait, run_id, run_id))
    for record in records:
        if record.ref.kind != "tool" or record.abandoned:
            continue
        if not abandoned.expired(run_id):
            blockers.add(("tool_operation", run_id, record.ref.operation_id))
            continue
        abandoned.degraded(run_id, "software_operation", record.ref.operation_id, "grace_expired")
        changes.append(
            ApplyOperationTransition(
                record, OperationTransition("applied", replace(record, abandoned=True))
            )
        )
    complete = not blockers
    progress: dict[str, object] = {
        "execution_facts": proof,
        "resources_settled": complete,
        **abandoned.facts(run_id),
    }
    # Preserve directly observed execution owners separately from resource cleanup.
    executing = bool(
        local.progression
        or local.construction_owners
        or local.dispatch_owners
        or local.inflight_invocation_ids
    )
    if executing or not progress.get("degraded_cleanup"):
        progress["execution_exited"] = not executing
    if children or proof["children_closed"]:
        progress["pending_children"] = len(children)
    if complete:
        progress["reason"] = "resources_settled"
    else:
        progress.update(_pending_cleanup_diagnostics(runtime, run_id, records, blockers))
    if previous == progress and not changes:
        return None
    delta = RunChanges(
        (*changes, SetMetadata({**facts.header.metadata, "cleanup": progress})), now_iso()
    )

    def publish() -> bool:
        runtime._state_port.apply(run_id, delta, expected_revision=facts.revision)
        if complete:
            runtime._execution_report_delivery.notify(run_id)
        else:
            _log_pending_change(run_id, previous, progress)
        return True

    return publish


def _log_pending_change(run_id: str, previous: object, progress: dict[str, object]) -> None:
    if isinstance(previous, Mapping) and all(
        previous.get(key) == progress[key] for key in ("blockers", "reason")
    ):
        return
    _LOGGER.info(
        "Run cleanup pending.",
        extra=structured_log_extra(
            run_id=run_id, reason=progress["reason"], blockers=progress["blockers"]
        ),
    )


def _pending_cleanup_diagnostics(
    runtime: AgentRuntime,
    run_id: str,
    records: tuple[OperationRecord, ...],
    blockers: set[_Blocker],
) -> dict[str, object]:
    budget = runtime._control.read_budget(run_id, "cleanup")
    assert budget is not None
    expired = (
        now() >= parse_iso(budget.deadline_at, "cleanup.deadline")
        or budget.attempts >= budget.attempt_limit
    )
    ordered = sorted(blockers)
    return {
        "budget": to_json_dict(budget),
        "blockers": tuple(dict(kind=k, owner=o, id=i) for k, o, i in ordered),
        "pending_operation_ids": tuple(record.ref.operation_id for record in records),
        "pending_resource_ids": tuple(
            key for kind, _, key in ordered if kind == "extension_resource"
        ),
        "reason": "budget_exhausted" if expired else "responsibility_pending",
    }


def commit_terminal_run(runtime: AgentRuntime, *, state: RunState, result: RunResult) -> RunHandle:
    """Hand the fixed candidate to the independent owner and wait only for one bounded pass."""
    if (
        result.error is not None
        and result.error.code == "runtime.no_progress"
        and result.output.get("stage") == "runtime"
        and result.output.get("reason") == "no_progress"
        and runtime._control.end_request(state.run_id) is None
        and runtime._control.snapshot(state.run_id).terminal is None
    ):
        from lagrange_os.runtime.runs.control_input import sync_control_input

        local = runtime._control.snapshot(state.run_id)
        current = runtime._state_port.read_control(state.run_id)
        if current.planning_eligibility != "no_progress":
            sync_control_input(runtime, state.run_id)
            return runtime._require_run(state.run_id)
        from lagrange_os.runtime.recovery.fences import prepare_physical_guard

        guard = prepare_physical_guard(runtime, ((state.run_id, current.state_revision),))
        retained = guard(
            lambda: (
                retain_terminal_request(
                    runtime,
                    state.run_id,
                    candidate=result,
                    reason=None,
                    finish_state=state,
                    expected_generation=local.generation,
                    source_revision=current.state_revision,
                )
                is not None
            )
        )
        if not retained:
            sync_control_input(runtime, state.run_id)
            return runtime._require_run(state.run_id)
    deadline = Deadline(min(state.controls.call_timeout_s, 1.0))
    completion = request_run_cleanup(
        runtime,
        state.run_id,
        candidate=result,
        reason=None,
        finish_state=state,
    )
    try:
        completion.result(timeout=deadline.remaining())
        terminal_write = runtime._control.abandoned.terminal_write(state.run_id)
        if terminal_write is not None:
            terminal_write.result(timeout=deadline.remaining())
    except TimeoutError:
        pass  # The actual worker and its original terminal decision remain owned.
    return runtime._require_run(state.run_id)


def close_run_resources(runtime: AgentRuntime, run_id: str) -> tuple[StructuredError, ...]:
    """Attempt explicitly owned resources only after the whole branch's actual users exit."""
    proof = run_execution_facts(runtime, run_id)
    if not all(proof.values()):
        return ()
    return runtime._extension_resources.close(ExtensionResourceOwner("run", run_id))
