"""Project original absolute wait/deadline facts into owned one-shot timers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta
from threading import Thread, Timer
from typing import TYPE_CHECKING, Literal

from lagrange_os.common.ids import new_global_id
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.time import format_iso, now, now_iso, parse_iso
from lagrange_os.harness.loop.wake import WakeReservation
from lagrange_os.harness.session.execution_budget import effective_soft_deadline
from lagrange_os.harness.session.facts import (
    InitializeExecutionBudget,
    RunChanges,
    RunFactSlice,
    SetPlanning,
    SetWake,
)
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunResult
from lagrange_os.harness.session.state_port import RunControlSnapshot
from lagrange_os.runtime.control import DeadlineExpiry, ResourceSnapshot, ResourceUseTicket
from lagrange_os.runtime.control.errors import ResourceUseSealed
from lagrange_os.runtime.control.incoming import ControlBudget

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


@dataclass(frozen=True)
class _TimerHandle:
    """Only process identity and the exact admitted reservation, never a Run fact cache."""

    run_id: str
    kind: Literal["wake", "deadline", "delegate_deadline", "recovery", "cleanup"]
    due_at: str
    generation: int
    source_revision: int
    timer: Timer
    reservation: WakeReservation | None = None
    budget: ControlBudget | None = None
    budget_version: int = 0


def _timers(runtime: AgentRuntime, run_id: str | None = None) -> tuple[ResourceSnapshot, ...]:
    return tuple(
        resource
        for resource in runtime._control.resources.snapshot()
        if isinstance(resource.handle, _TimerHandle)
        and (run_id is None or resource.handle.run_id == run_id)
    )


def _close_timer(
    runtime: AgentRuntime,
    resource: ResourceSnapshot,
    *,
    replacing: bool = False,
) -> bool:
    """Claim cancellation once. Only the joiner may confirm a deferred close."""
    handle = resource.handle
    assert isinstance(handle, _TimerHandle)
    resources = runtime._control.resources
    key = resource.resource_id
    ticket = resources.claim_resource_close(key)
    if ticket is None:
        return False
    closed = False
    try:
        handle.timer.cancel()
        closed = not handle.timer.is_alive()
    finally:
        resources.finish_resource_close(ticket, closed=closed)

    release = handle.budget is None or replacing
    if closed:
        if release:
            resources.release_resource(key)
        return True

    def exited() -> None:
        handle.timer.join()
        # The first claim sealed this handle. Competing cleanup passes must not
        # take this receipt and publish it after the only exit notification.
        if any(item.handle is handle for item in _timers(runtime, handle.run_id)):
            final = resources.claim_resource_close(key, resume=True)
            if final is not None:
                confirmed = resources.finish_resource_close(final, closed=True)
                if confirmed and release:
                    resources.release_resource(key)
        _notify_cleanup(runtime, handle.run_id)

    Thread(target=exited, name="os-timer-exit", daemon=True).start()
    return False


def _can_project(runtime: AgentRuntime, run_id: str, generation: int) -> bool:
    local = runtime._control.snapshot(run_id)
    return (
        runtime._control.execution_permitted(run_id)
        and not local.closing
        and local.generation == generation
    )


def _schedule(
    runtime: AgentRuntime,
    run_id: str,
    *,
    kind: Literal["wake", "deadline", "delegate_deadline"],
    due_at: str,
    generation: int,
    source_revision: int,
    reservation: WakeReservation | None = None,
    budget_version: int = 0,
) -> None:
    identity = reservation.token if reservation is not None else due_at
    resource_id = f"timer:{run_id}:{kind}:{identity}:{generation}:{budget_version}"
    for resource in _timers(runtime, run_id):
        handle = resource.handle
        assert isinstance(handle, _TimerHandle)
        if handle.kind != kind:
            continue
        if (
            handle.generation > generation
            or handle.source_revision > source_revision
            or handle.budget_version > budget_version
        ):
            return  # An older projector must never close a newer reservation.
        if (
            resource.resource_id == resource_id
            and not resource.sealed
            and (handle.timer.ident is None or handle.timer.is_alive())
        ):
            return
        _close_timer(runtime, resource)
    if not _can_project(runtime, run_id, generation):
        return
    try:
        construction = runtime._control.resources.reserve_construction(
            new_global_id("timer_factory"), run_id=run_id
        )
    except RuntimeError:
        if not _can_project(runtime, run_id, generation):
            return
        raise
    if construction.generation != generation or not runtime._control.resources.start_construction(
        construction
    ):
        runtime._control.resources.finish_construction(construction)
        _notify_cleanup(runtime, run_id)
        return
    registered = False
    try:
        timer = Timer(
            max(0.0, (parse_iso(due_at, "timer.due_at") - now()).total_seconds()),
            _fire_timer,
            (runtime, resource_id),
        )
        timer.daemon = True
        handle = _TimerHandle(
            run_id,
            kind,
            due_at,
            generation,
            source_revision,
            timer,
            reservation,
            budget_version=budget_version,
        )
        try:
            runtime._control.resources.register_construction_resource(
                construction, resource_id, handle=handle
            )
        except ValueError:
            if not any(item.resource_id == resource_id for item in _timers(runtime, run_id)):
                raise
            timer.cancel()  # Another factory already published this exact projection.
        else:
            registered = True
    finally:
        result = runtime._control.resources.finish_construction(construction)
    if registered:
        _publish_timer(runtime, resource_id, handle, result.publish)


def _publish_timer(
    runtime: AgentRuntime, resource_id: str, handle: _TimerHandle, publish: bool
) -> None:
    run_id = handle.run_id
    published_resource = next(
        (item for item in _timers(runtime, run_id) if item.handle is handle), None
    )
    if published_resource is None:
        return
    if not publish:
        _close_timer(runtime, published_resource)
        return
    try:
        use = runtime._control.resources.acquire_resources((resource_id,), run_id=run_id)
    except RuntimeError:
        # Closing won after the factory returned and before actual Timer.start.
        _close_timer(runtime, published_resource)
        return
    _start_timer(runtime, handle, use)


def _start_timer(runtime: AgentRuntime, handle: _TimerHandle, use: ResourceUseTicket) -> None:
    """Return the start lease and honor a close that sealed this very timer meanwhile."""
    started = False
    try:
        handle.timer.start()
        started = True
    finally:
        runtime._control.resources.release_resources(use)
        current = next(
            (item for item in _timers(runtime, handle.run_id) if item.handle is handle), None
        )
        if current is not None and (not started or current.sealed):
            closed = _close_timer(runtime, current)
            if closed and current.sealed:
                _notify_cleanup(runtime, handle.run_id)


def _fire_timer(runtime: AgentRuntime, resource_id: str) -> None:
    resource = next((item for item in _timers(runtime) if item.resource_id == resource_id), None)
    if resource is None or resource.sealed:
        return
    handle = resource.handle
    assert isinstance(handle, _TimerHandle)
    try:
        use = (
            runtime._control.resources.acquire_software_resources(
                (resource_id,), run_id=resource.run_id
            )
            if resource.run_id is not None
            else runtime._control.resources.acquire_resources((resource_id,))
        )
    except (KeyError, RuntimeError):
        # A cancelled projection cannot re-enter after close seals resource use.
        return
    try:
        if handle.kind == "wake":
            assert handle.reservation is not None
            deliver_wake(runtime, handle.run_id, handle.reservation, generation=handle.generation)
        elif handle.kind in {"deadline", "delegate_deadline"}:
            expire_deadline(
                runtime,
                handle.run_id,
                handle.due_at,
                generation=handle.generation,
                budget_version=handle.budget_version,
                hard=handle.kind == "delegate_deadline",
            )
        else:
            assert handle.budget is not None
            current = runtime._control.read_budget(handle.budget.scope_id, handle.budget.purpose)
            occurred_at = now_iso()
            if (
                current is not None
                and not current.deadline_delivered
                and current.budget_id == handle.budget.budget_id
                and current.deadline_at == handle.budget.deadline_at
                and parse_iso(occurred_at, "budget.now")
                >= parse_iso(current.deadline_at, "budget.deadline")
                and runtime._control.deliver_budget_deadline(handle.budget, now=occurred_at)
            ):
                # Mark expiry delivered before submitting so the woken worker always
                # observes deadline_delivered=True; failed submission restores it.
                try:
                    runtime._work.submit(handle.budget.purpose, handle.budget.scope_id)
                except BaseException:
                    runtime._control.restore_budget_deadline(handle.budget)
                    raise
    finally:
        runtime._control.resources.release_resources(use)
        _notify_cleanup(runtime, handle.run_id)


def _notify_cleanup(runtime: AgentRuntime, run_id: str) -> None:
    from lagrange_os.runtime.runs.cleanup import resume_run_cleanup

    resume_run_cleanup(runtime, run_id)


def sync_wake(runtime: AgentRuntime, run_id: str) -> None:
    """Project only the current original token, iteration and absolute due time."""
    local = runtime._control.snapshot(run_id)
    project_wake(
        runtime,
        runtime._state_port.read_control(run_id),
        generation=local.generation,
        trusted_latest=True,
    )


def project_wake(
    runtime: AgentRuntime,
    facts: RunControlSnapshot,
    *,
    generation: int,
    trusted_latest: bool = False,
) -> None:
    """Update timers from one confirmed version without retiring newer projections."""
    run_id = facts.run_id
    local = runtime._control.snapshot(run_id)
    if local.generation != generation:
        return
    if not trusted_latest:
        latest = runtime._state_port.read_control(run_id)
        if latest.state_revision > facts.state_revision:
            facts = latest
    reservation = facts.wake_reservation
    if (
        not runtime._control.execution_permitted(run_id)
        or local.closing
        or local.terminal is not None
        or facts.status in TERMINAL_RUN_STATUSES
        or reservation is None
        or reservation.delivered
    ):
        for resource in _timers(runtime, run_id):
            handle = resource.handle
            if (
                isinstance(handle, _TimerHandle)
                and handle.kind == "wake"
                and handle.generation <= generation
                and handle.source_revision <= facts.state_revision
            ):
                _close_timer(runtime, resource)
        return
    _schedule(
        runtime,
        run_id,
        kind="wake",
        due_at=reservation.due_at,
        generation=local.generation,
        source_revision=facts.state_revision,
        reservation=reservation,
    )


def deliver_wake(
    runtime: AgentRuntime,
    run_id: str,
    reservation: WakeReservation,
    *,
    generation: int,
) -> None:
    """Hand the original expiry to the sole progression owner, including while I/O is pending."""
    _trace_wake(runtime, run_id, reservation, "callback_entered")
    occurred_at = now_iso()
    if parse_iso(occurred_at, "wake.now") < parse_iso(reservation.due_at, "wake.due_at"):
        return
    local = runtime._control.snapshot(run_id)
    if (
        not runtime._control.execution_permitted(run_id)
        or local.closing
        or local.generation != generation
        or local.terminal is not None
    ):
        return
    facts = runtime._state_port.read_control(run_id)
    if (
        facts.status in TERMINAL_RUN_STATUSES
        or facts.wake_reservation != reservation
        or reservation.delivered
    ):
        return
    # Control retains this request as dirty while an original commit is unresolved.
    # Its actual ACK resumes the same owner; the Timer does not own a storage retry.
    _trace_wake(runtime, run_id, reservation, "progression_requested")
    runtime._dispatcher.submit_after_inflight(run_id)


def _trace_wake(
    runtime: AgentRuntime, run_id: str, reservation: WakeReservation, stage: str
) -> None:
    runtime._diagnostics.emit(
        run_id,
        "wake_delivery",
        {
            "wake_token": reservation.token,
            "iteration_id": reservation.iteration_id,
            "wake_due_at": reservation.due_at,
            "stage": stage,
        },
    )


def consume_due_wake(runtime: AgentRuntime, facts: RunControlSnapshot) -> RunControlSnapshot:
    """Consume the current due reservation in ordinary progression with the original CAS."""
    reservation = facts.wake_reservation
    occurred_at = now_iso()
    if (
        facts.status in TERMINAL_RUN_STATUSES
        or reservation is None
        or reservation.delivered
        or parse_iso(occurred_at, "wake.now") < parse_iso(reservation.due_at, "wake.due_at")
    ):
        return facts
    revision = facts.planning_input_revision + 1
    receipt, _ = runtime._state_port.apply_progression(
        facts,
        RunChanges(
            (
                SetWake(replace(reservation, delivered=True)),
                SetPlanning(input_revision=revision, non_result_revision=revision),
            ),
            occurred_at,
        ),
    )
    return receipt.after


def start_deadline(
    runtime: AgentRuntime, facts: RunFactSlice, *, generation: int
) -> RunControlSnapshot:
    """Persist the original Root budget and project this Run's effective deadlines."""
    control = facts.control
    if facts.header.execution_deadline_at is None:
        sampled = now()
        target = sampled + timedelta(seconds=facts.header.controls.max_duration_s)
        if facts.header.parent_run_id is not None:
            raise ValueError(
                "A child must retain its original delegated budget before progression."
            )
        deadline = format_iso(target)
        receipt, _ = runtime._state_port.apply_progression(
            control,
            RunChanges((InitializeExecutionBudget(deadline),), format_iso(sampled)),
        )
        control = receipt.after
        facts = replace(
            facts,
            header=replace(
                facts.header, execution_deadline_at=deadline, base_soft_deadline_at=deadline
            ),
            revision=control.state_revision,
            control=control,
        )
    project_deadlines(runtime, facts, generation=generation)
    return control


def project_deadlines(
    runtime: AgentRuntime,
    facts: RunFactSlice,
    *,
    generation: int,
    root_budget: tuple[float, int] | None = None,
) -> None:
    """Project both deadlines from the original baselines and a confirmed Root budget."""
    header = facts.header
    if root_budget is None:
        root_budget = (
            runtime._state_port.root_budget(header) if runtime._control.hooks else (0.0, 0)
        )
        schedule_hard = True
    else:
        schedule_hard = False
    paused_total, version = root_budget
    soft = effective_soft_deadline(header, paused_total)
    hard = header.hard_delegate_deadline_at
    if runtime._control.hooks is not None:
        assert runtime._hooks is not None
        runtime._hooks.observe_deadlines(header.run_id, soft, hard, budget_version=version)
    if soft is not None:
        _schedule(
            runtime,
            header.run_id,
            kind="deadline",
            due_at=soft,
            generation=generation,
            source_revision=facts.revision,
            budget_version=version,
        )
    if hard is not None and schedule_hard:
        _schedule(
            runtime,
            header.run_id,
            kind="delegate_deadline",
            due_at=hard,
            generation=generation,
            source_revision=facts.revision,
        )


def expire_deadline(
    runtime: AgentRuntime,
    run_id: str,
    due_at: str,
    *,
    generation: int,
    budget_version: int = 0,
    hard: bool = False,
) -> None:
    """Control the original Run even when Recovery or storage blocks business work.

    The original hard deadline always applies. A soft deadline must still
    match the current in-memory projection and must not be frozen.
    """
    if now() < parse_iso(due_at, "execution_deadline_at"):
        return
    from lagrange_os.runtime.runs.cleanup import request_run_cleanup

    error = runtime_error("runtime.total_budget_exhausted", "Run total duration expired.")
    candidate = RunResult(run_id, "failed", error=error, completed_at=now_iso())
    if runtime._control.hooks is not None:
        deadline = DeadlineExpiry(due_at, generation, budget_version, hard=hard)
        request_run_cleanup(
            runtime, run_id, candidate=candidate, reason="total_budget_exhausted", deadline=deadline
        )
        return
    local = runtime._control.find_snapshot(run_id)
    if (
        local is None
        or local.closing
        or local.terminal is not None
        or local.generation < generation
    ):
        return
    request_run_cleanup(runtime, run_id, candidate=candidate, reason="total_budget_exhausted")


def cancel_timers(runtime: AgentRuntime, run_id: str | None = None) -> None:
    """Seal projections before cancel/join; late callbacks cannot acquire their resource."""
    for resource in _timers(runtime, run_id):
        if isinstance(resource.handle, _TimerHandle) and resource.handle.budget is None:
            _close_timer(runtime, resource)


def ensure_budget_deadline(runtime: AgentRuntime, budget: ControlBudget) -> None:
    """Project the original cleanup/recovery deadline even when business admission is sealed."""
    current = runtime._control.read_budget(budget.scope_id, budget.purpose)
    if current is None or current.deadline_delivered or current.deadline_at != budget.deadline_at:
        return
    resource_id = f"timer:{budget.budget_id}:{budget.deadline_at}"
    for resource in _timers(runtime, budget.scope_id):
        handle = resource.handle
        assert isinstance(handle, _TimerHandle)
        if handle.budget is None or handle.budget.budget_id != budget.budget_id:
            continue
        if resource.sealed or resource.closed:
            # The original budget projection is retiring or actually retired.
            # Repeated Close must not turn that proof into another timer, and
            # retirement does not pretend the deadline input was delivered.
            return
        if handle.due_at <= budget.deadline_at and (
            handle.timer.ident is None or handle.timer.is_alive()
        ):
            return
        _close_timer(runtime, resource, replacing=True)
    run_id = None if budget.scope_id == runtime.runtime_instance_id else budget.scope_id
    timer = Timer(
        max(0.0, (parse_iso(budget.deadline_at, "budget.deadline_at") - now()).total_seconds()),
        _fire_timer,
        (runtime, resource_id),
    )
    timer.daemon = True
    handle = _TimerHandle(
        budget.scope_id, budget.purpose, budget.deadline_at, 0, 0, timer, budget=budget
    )
    try:
        runtime._control.resources.register_resource(
            resource_id, run_id=run_id, handle=handle, control_resource=True
        )
    except ResourceUseSealed:
        # Scope settlement won before this projection was owned or started.
        # The original budget and any retained fact work keep their identities.
        return
    except ValueError:
        if not any(
            resource.resource_id == resource_id for resource in _timers(runtime, budget.scope_id)
        ):
            raise
        return
    use = runtime._control.resources.acquire_registered_resource(resource_id, handle=handle)
    if use is None:
        # Cleanup or a tighter budget already retired this original projection.
        return
    _start_timer(runtime, handle, use)


def retire_finished_timers(runtime: AgentRuntime, scope_id: str) -> None:
    """Join exited projections without cancelling a still-live original deadline."""
    for resource in _timers(runtime, scope_id):
        handle = resource.handle
        assert isinstance(handle, _TimerHandle)
        if handle.timer.ident is not None and not handle.timer.is_alive():
            if handle.budget is not None:
                current = runtime._control.read_budget(
                    handle.budget.scope_id, handle.budget.purpose
                )
                if current is not None and not current.deadline_delivered:
                    continue  # An unaccepted expiry remains a visible original obligation.
            _close_timer(runtime, resource)


def pending_budget_timer_ids(runtime: AgentRuntime, scope_id: str) -> tuple[str, ...]:
    """Identify every budget projection whose actual exit is outstanding."""
    return tuple(
        resource.resource_id
        for resource in _timers(runtime, scope_id)
        if isinstance(resource.handle, _TimerHandle)
        and resource.handle.budget is not None
        and not resource.closed
    )


def cancel_budget_timers(runtime: AgentRuntime, scope_id: str) -> bool:
    """Retire only this scope's budget projections after its actual responsibility settles."""
    for resource in _timers(runtime, scope_id):
        if isinstance(resource.handle, _TimerHandle) and resource.handle.budget is not None:
            _close_timer(runtime, resource)
    return not pending_budget_timer_ids(runtime, scope_id)


def detach_timers(runtime: AgentRuntime, run_id: str) -> None:
    """Cancelled daemon timers retain only their genuine outstanding callback references."""
    for resource in _timers(runtime, run_id):
        handle = resource.handle
        assert isinstance(handle, _TimerHandle)
        if handle.budget is not None and not resource.sealed:
            continue
        handle.timer.cancel()
        if handle.timer.is_alive() and runtime._control.abandoned.detach_resource(
            resource.resource_id, None
        ):
            runtime._control.abandoned.degraded(
                run_id, "software_invocation", resource.resource_id, "grace_expired"
            )
