"""Canonical Run registration followed by original external ACK and atomic binding."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Literal

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.errors import StructuredError
from lagrange_os.common.time import now, now_iso, parse_iso
from lagrange_os.harness.session.run import RunResult
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.contracts.execution import (
    ChildRunRegistration,
    ChildRunRegistrationResult,
    RootRunRegistration,
    RunRegistrationPending,
    RunRegistrationResult,
    validate_registration_receipt,
)
from lagrange_os.runtime.execution_records.delivery import terminal_update
from lagrange_os.runtime.operations.invocations import notify_invocation_return
from lagrange_os.runtime.runs._start_write import (
    claim_registration_attempt,
    registration_progress,
)
from lagrange_os.runtime.runs.state.originals import registration_request
from lagrange_os.runtime.storage import contracts as storage
from lagrange_os.runtime.storage.budgets import delivery_remaining

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def pending_registration_ids(runtime: AgentRuntime) -> tuple[str, ...]:
    """Find confirmed Run identities that still await their first execution authority."""
    return tuple(
        run_id
        for run_id in runtime._control.run_ids()
        if (local := runtime._control.find_snapshot(run_id)) is not None
        and not local.execution_admitted
        and not local.terminal_committed
    )


def _remaining(runtime: AgentRuntime, run_id: str, progress: storage.HandoffProgress) -> float:
    """A registration cannot outlive its own budget or any closing ancestor."""
    if progress.attempts >= progress.attempt_limit:
        return 0.0
    deadline = progress.deadline_at
    scope: str | None = run_id
    while scope is not None:
        cleanup = runtime._control.read_budget(scope, "cleanup")
        if cleanup is not None:
            deadline = min(deadline, cleanup.deadline_at)
        scope = (
            None
            if scope == runtime.runtime_instance_id
            else runtime._control.parent_run_id(scope) or runtime.runtime_instance_id
        )
    return max(0.0, (parse_iso(deadline, "registration.deadline") - now()).total_seconds())


def retry_pending_registration(runtime: AgentRuntime, run_id: str) -> bool:
    """Wake the original Start at most at its deadline for a final receipt lookup."""
    progress = registration_progress(runtime._state_port, run_id)
    if (
        not progress.attempts
        or progress.terminal_reason
        or progress.status in {"confirmed", "rejected"}
    ):
        return False
    delay = min(_remaining(runtime, run_id, progress), 0.5 * 2 ** min(progress.attempts, 3))
    runtime._execution_report_delivery.retry_registration(run_id, delay)
    return True


def confirm_registration(runtime: AgentRuntime, run_id: str) -> None:
    """Retry the original RPC from its canonical handoff and save an actual final reply."""
    deadline = Deadline(runtime._scene_profile.call_timeout_s)
    registration = runtime._state_port.read_registration(run_id, deadline=deadline)
    request = registration_request(registration)
    if not isinstance(request, RootRunRegistration):
        raise ValueError("Only root admission awaits registration.")
    reply = runtime._state_port._read(
        run_id,
        storage.ReadOriginal(storage.OriginalRef("registration-reply", 1, run_id)),
        deadline=deadline,
    ).value
    progress = None
    if isinstance(reply, storage.OriginalRecord):
        result = reply.payload
    else:
        progress, result = _receive_registration(runtime, request, deadline)
    validate_registration_receipt(request, result)
    assert isinstance(result, RunRegistrationResult)
    if result.status == "pending":
        raise RunRegistrationPending(run_id=run_id, request_id=request.request_id)
    if progress is not None:
        runtime._state_port.confirm_registration(result, progress=progress)
    if result.status == "rejected":
        raise RuntimeContractError(
            "runtime.registration.rejected", "Original Run registration was rejected."
        )
    if progress is None and runtime._state_port.read_binding(run_id) is None:
        raise RuntimeContractError(
            "runtime.registration.binding_missing",
            "Confirmed registration has no canonical binding.",
        )


def _receive_registration(
    runtime: AgentRuntime,
    request: RootRunRegistration,
    deadline: Deadline,
) -> tuple[storage.HandoffProgress, RunRegistrationResult]:
    try:
        progress = _claim_attempt(runtime, request.run_id, io_deadline=deadline)
    except RunRegistrationPending:
        return _read_registration_receipt(runtime, request, deadline)
    try:
        with _registration_resources(runtime, request.run_id):
            timeout_s = delivery_remaining(progress, timeout_s=deadline.remaining())
            return progress, runtime._execution_records.register_root_run(
                request, timeout_s=timeout_s
            )
    except Exception as error:
        raise RunRegistrationPending(
            run_id=request.run_id, request_id=request.request_id
        ) from error


def _read_registration_receipt(
    runtime: AgentRuntime,
    request: RootRunRegistration,
    deadline: Deadline,
) -> tuple[storage.HandoffProgress, RunRegistrationResult]:
    """Check the original without resending. Failed reads cannot extend the budget."""
    reader = getattr(runtime._execution_records, "read_registration_receipt", None)
    progress = registration_progress(runtime._state_port, request.run_id, deadline=deadline)
    failure: Exception | None = None
    if progress.attempts and not progress.terminal_reason and callable(reader):
        try:
            with _registration_resources(runtime, request.run_id):
                result = reader(request, timeout_s=deadline.remaining())
            if result is not None:
                validate_registration_receipt(request, result)
                if isinstance(result, RunRegistrationResult) and result.status != "pending":
                    return progress, result
        except Exception as error:
            failure = error
    if not progress.terminal_reason:
        if _remaining(runtime, request.run_id, progress):
            raise RunRegistrationPending(
                run_id=request.run_id, request_id=request.request_id
            ) from failure
        claim_registration_attempt(
            runtime._state_port, terminal_update(progress, "budget_exhausted")
        )
    raise RuntimeContractError(
        "runtime.registration.budget_exhausted", "Original registration remains unconfirmed."
    ) from failure


def deliver_child_registration(
    runtime: AgentRuntime,
    request: ChildRunRegistration,
    progress: storage.HandoffProgress,
    deadline: Deadline,
) -> bool:
    """Deliver this shard's original child request without reacquiring execution authority."""
    port = runtime._state_port
    if request.run_id != progress.reference.run_id:
        raise ValueError("Registration request belongs to a different Run.")
    if port.read_binding(request.parent_run_id, deadline=deadline) is None:
        parent = registration_progress(port, request.parent_run_id, deadline=deadline)
        if parent.terminal_reason != "receiver_rejected":
            return False
        # Only the receiver can settle a dependency it definitively refused.
    with _registration_resources(runtime, request.run_id):
        result = _send_child(runtime, request, deadline.remaining())
    validate_registration_receipt(request, result)
    if result.status == "pending":
        return False
    port.confirm_registration(result, progress=progress)
    if result.status == "confirmed" and result.external_run_id is not None:
        runtime._diagnostics.bind_external(request.run_id, result.external_run_id)
    return True


def _send_child(
    runtime: AgentRuntime, request: ChildRunRegistration, timeout_s: float
) -> ChildRunRegistrationResult:
    parent, action, child = request.parent_run_id, request.trigger_action_id, request.run_id
    trace = partial(
        runtime._diagnostics.delegate_stage,
        parent,
        action,
        child,
        "hub_registration",
    )
    trace("entered")
    try:
        reply = runtime._execution_records.register_child_run(request, timeout_s=timeout_s)
    except Exception as error:
        trace("exception", error=error)
        raise
    status = reply.status if isinstance(reply, ChildRunRegistrationResult) else "invalid_reply"
    trace(status)
    return reply


@contextmanager
def _registration_resources(runtime: AgentRuntime, run_id: str) -> Iterator[None]:
    """Retain the actual Runtime receiver only while making its registration call."""
    receiver = next(
        item.registered.manifest.id
        for item in runtime._resolved_extensions
        if item.registered.manifest.type == "execution_records"
    )
    resources = runtime._extension_resources.resource_ids(runtime._runtime_resource_owner, receiver)
    use = runtime._control.resources.acquire_resources(resources)
    try:
        yield
    finally:
        runtime._control.resources.release_resources(use)
        notify_invocation_return(runtime, run_id)


def _claim_attempt(
    runtime: AgentRuntime, run_id: str, *, io_deadline: Deadline
) -> storage.HandoffProgress:
    """Spend one attempt before the external receiver is entered."""
    port = runtime._state_port
    if not port._writer.owns(run_id):
        return port._writer.call(
            run_id, partial(_claim_attempt, runtime, run_id, io_deadline=io_deadline)
        )
    progress = registration_progress(port, run_id, deadline=io_deadline)
    local = runtime._control.snapshot(run_id)
    if progress.terminal_reason or (
        (local.closing or local.ending_requested)
        and (
            not progress.attempts
            or callable(getattr(runtime._execution_records, "read_registration_receipt", None))
        )
    ):
        raise RunRegistrationPending(run_id=run_id, request_id=f"{run_id}:register")
    remaining = _remaining(runtime, run_id, progress)
    if not remaining:
        raise RunRegistrationPending(run_id=run_id, request_id=f"{run_id}:register")
    io_deadline.tighten(remaining)
    return claim_registration_attempt(
        port,
        storage.HandoffUpdate(
            progress.reference,
            progress.receiver_id,
            progress.revision,
            "unknown",
            progress.attempts + 1,
            deadline_at=progress.deadline_at,
            attempt_limit=progress.attempt_limit,
            started_at=progress.started_at,
        ),
        deadline=io_deadline,
    )


def report_uninitialized_run(
    runtime: AgentRuntime,
    run_id: str,
    *,
    status: Literal["failed", "cancelled"],
    error: StructuredError | None = None,
) -> None:
    """Transfer a canonically registered, unconstructed Run to ordinary terminal cleanup."""
    from lagrange_os.runtime.runs.cleanup import request_run_cleanup

    runtime._state_port.read_registration(run_id)
    request_run_cleanup(
        runtime,
        run_id,
        candidate=RunResult(
            run_id,
            status,
            error=error,
            completed_at=now_iso(),
        ),
        reason="Run start did not complete",
    )
