"""Bounded explicit query and Stop calls against the original provider."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import TimeoutError
from functools import partial
from threading import Timer
from typing import TYPE_CHECKING, Literal, Mapping, cast

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.common.time import now, now_iso, parse_iso
from lagrange_os.harness.devices.interfaces import RuntimeDeviceInterface
from lagrange_os.harness.governance.human_tasks import HumanTaskProvider, HumanTaskRequest
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.loop.payloads import OperationControlPayload
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
    operation_record_payload,
)
from lagrange_os.harness.recovery.contracts import RecoveryHumanVerification
from lagrange_os.harness.session.decision_groups import (
    decision_action_id,
    operation_control_action_id,
)
from lagrange_os.harness.session.facts import CountControlCall, RunChanges, RunReadSet
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.session.state_port import RunEvidencePending, RunRevisionConflict
from lagrange_os.harness.tools.contracts import CallCancellationResult
from lagrange_os.harness.tools.interfaces import ToolProvider, ToolRuntimeDeps
from lagrange_os.runtime.control import AcceptanceTicket, InvocationReference, InvocationTicket
from lagrange_os.runtime.operations.cancellation import (
    stop_control_id,
    stop_phase_depends_on_return,
)
from lagrange_os.runtime.operations.invocations import (
    BoundOperationReporter,
    InvocationOwner,
    PreparedInvocation,
    notify_invocation_return,
)
from lagrange_os.runtime.operations.status_updates import (
    accept_control_return,
    commit_device_local_uncertainty,
    report_operation_status,
)

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def request_query(
    runtime: AgentRuntime, record: OperationRecord, *, generation: int, deadline_at: str
) -> None:
    """Schedule one bounded Recovery supplement for this exact original evidence version."""
    local = runtime._control.snapshot(record.ref.run_id)
    if local.generation != generation or now_iso() >= deadline_at:
        return
    original = _original(runtime, record)
    if original is None:
        return
    query_id = (
        f"query:{original.ticket.call_id}:{generation}:"
        f"{stable_json_hash(operation_record_payload(record))}"
    )
    runtime._work.submit_call(
        "query",
        query_id,
        partial(
            call_original_control,
            runtime,
            original.ticket.call_id,
            query_id,
            kind="query",
            generation=generation,
            deadline_at=deadline_at,
        ),
        run_id=original.ticket.run_id,
    )


def call_original_control(
    runtime: AgentRuntime,
    call_id: str,
    control_id: str,
    *,
    kind: Literal["stop", "query"],
    reason: str | None = None,
    generation: int | None = None,
    deadline_at: str | None = None,
    phase_by_return: bool = False,
) -> (
    Literal[
        "queried",
        "requested",
        "not_dispatched",
        "unsupported",
        "rejected",
        "budget_exhausted",
        "failed",
    ]
    | None
):
    """Claim in the actual worker immediately before I/O; transfer its exact return to
    acceptance. None means its retained acceptance awaits fact confirmation.
    """
    lease = (
        runtime._control.calls.claim_control(call_id, control_id, phase_by_return=phase_by_return)
        if kind == "stop"
        else runtime._control.calls.claim_query(call_id, control_id)
    )
    if lease is None:
        return "rejected"
    request = lease.invocation.request
    owner = request.control_handle
    if not isinstance(owner, InvocationOwner):
        rejected = runtime._control.calls.finish_control(lease)
        runtime._control.calls.finish_acceptance(rejected, disposition="rejected")
        notify_invocation_return(runtime, request.run_id)
        return "rejected"
    value = None
    failure = None
    call_disposition: Literal["requested", "not_dispatched", "unsupported"] | None = None
    try:
        if generation is not None:
            local = runtime._control.snapshot(request.run_id)
            if local.generation != generation or deadline_at is None or now_iso() >= deadline_at:
                return "rejected"
            if (
                runtime._control.claim_budget_attempt(local.root_run_id, "recovery", now=now_iso())
                is None
            ):
                return "budget_exhausted"
        returned = _call_owner(runtime, lease.invocation, kind, reason)
        if isinstance(returned, OperationStatusUpdate):
            if owner.operation is None:
                raise ValueError("Control result requires its original Operation.")
            BoundOperationReporter(runtime, owner.operation, call_id).validate_identity(returned)
        elif kind == "query" and (owner.operation is None or owner.operation.kind != "delegation"):
            raise TypeError("The original provider query must return an OperationStatusUpdate.")
        # An invalid return never reaches the acceptance performed in finally.
        value = returned
        if isinstance(returned, CallCancellationResult):
            call_disposition = returned.disposition
    except Exception as error:
        failure = error
    finally:
        acceptance = runtime._control.calls.finish_live_control(lease)
        if acceptance is None:
            if request.device_id is not None and runtime._control.is_closing:
                runtime._device_resources.notify_cleanup_progress(request.device_id)
            if (
                kind == "stop"
                and request.device_id is not None
                and isinstance(value, OperationStatusUpdate)
            ):
                report_operation_status(runtime, value, call_id=call_id, bound_device=True)
        elif request.device_id is not None and kind == "stop":
            _handoff_physical_return(runtime, owner, acceptance, value, failed=failure is not None)
        else:
            try:
                if isinstance(value, OperationStatusUpdate):
                    accept_control_return(runtime, value, acceptance=acceptance)
                else:
                    # A cancellation acknowledgement is not execution evidence.
                    runtime._control.calls.finish_acceptance(acceptance, disposition="rejected")
                    if failure is not None and owner.operation is not None:
                        runtime._diagnostics.emit(
                            request.run_id,
                            "operation_observation_failed",
                            {
                                "operation_id": owner.operation.operation_id,
                                "error_code": "operation.control.failed",
                            },
                        )
            finally:
                notify_invocation_return(runtime, request.run_id)
    if acceptance is None:
        return None
    if failure is not None:
        return "failed"
    if kind == "query":
        return "queried"
    return call_disposition or "requested"


def _handoff_physical_return(
    runtime: AgentRuntime,
    owner: InvocationOwner,
    acceptance: AcceptanceTicket,
    value: object,
    *,
    failed: bool,
) -> None:
    """Give a returned native result to its Run writer without consuming Stop capacity."""
    from lagrange_os.runtime.runs.cleanup import resume_run_cleanup

    operation = owner.operation
    admitted = False

    def persist() -> None:
        try:
            write()
        finally:
            # Both recipients own their PG reads. Never wait on another writer here.
            runtime._recovery.submit(run_id)
            resume_run_cleanup(runtime, run_id)

    try:
        assert operation is not None
        run_id = operation.run_id
        write: Callable[[], object]
        if isinstance(value, OperationStatusUpdate):
            write = partial(accept_control_return, runtime, value, acceptance=acceptance)
        elif failed:
            write = partial(
                commit_device_local_uncertainty,
                runtime,
                operation,
                runtime_error(
                    "operation.control.failed", "The original provider control call failed."
                ),
                acceptance=acceptance,
            )
        else:
            return
        runtime._state_port._writer.submit(run_id, persist)
        admitted = True
    finally:
        if not admitted:
            # The source remains replayable until an actual writer takes responsibility.
            runtime._control.calls.finish_acceptance(acceptance, disposition="rejected")


def _call_owner(
    runtime: AgentRuntime,
    original: InvocationReference,
    kind: Literal["stop", "query"],
    reason: str | None,
) -> object:
    owner = original.request.control_handle
    assert isinstance(owner, InvocationOwner)
    run_id, call_id = original.ticket.run_id, original.ticket.call_id
    provider = owner.provider
    operation = owner.operation
    if isinstance(provider, ToolProvider):
        if kind == "stop" and not original.returned:
            return provider.cancel_call(call_id, reason)
    if operation is None:
        return CallCancellationResult("unsupported")
    if operation.kind == "delegation":
        _control_child(runtime, operation, kind, reason)
        return None  # Child owner propagates its actual canonical result.
    if provider is None:
        return None
    if kind == "stop":
        return cast(
            ToolProvider | HumanTaskProvider | RuntimeDeviceInterface, provider
        ).cancel_operation(operation.operation_id, reason)
    components = runtime._components[run_id]
    if operation.device_id is not None:
        if operation.decision_group_id is None or operation.decision_index is None:
            raise ValueError("Physical control requires its original Action association.")
        action_id = decision_action_id(operation.decision_group_id, operation.decision_index)
        sink = components.create_observation_sink(action_id, frozenset({operation.device_id}))
        try:
            return cast(RuntimeDeviceInterface, provider).get_operation(
                operation.operation_id, world_state=components.world_state_reader, observations=sink
            )
        finally:
            sink.close()
    if operation.kind == "tool":
        if owner.device_query is not None:
            return owner.device_query.get_operation()
        return cast(ToolProvider, provider).get_operation(
            operation.operation_id,
            ToolRuntimeDeps(
                world_state=components.world_state_reader,
                results=BoundOperationReporter(runtime, operation, call_id),
            ),
        )
    return cast(HumanTaskProvider, provider).get_operation(operation.operation_id)


def _original(
    runtime: AgentRuntime, record: OperationRecord, *, action_id: str | None = None
) -> InvocationReference | None:
    candidates = tuple(
        item
        for item in runtime._control.calls.invocations(record.ref.run_id)
        if item.dispatched
        and item.request.operation_id == record.ref.operation_id
        and item.request.device_id == record.ref.device_id
        and item.request.dispatch_epoch == record.ref.dispatch_epoch
        and (action_id is None or _owns_action(item, action_id))
    )
    return max(candidates, key=lambda item: item.ticket.token, default=None)


def _owns_action(invocation: InvocationReference, action_id: str) -> bool:
    owner = invocation.request.control_handle
    return isinstance(owner, InvocationOwner) and owner.action_id == action_id


def _control_records(
    runtime: AgentRuntime, state: RunState, target_action_id: str
) -> tuple[OperationRecord, ...]:
    """Return business Operation records for one Action in current-owner order.

    Approval and recovery verification Operations share the Action association for
    reporting, but they are not ordinary control targets.  When an Action has
    multiple attempts, an actively retained invocation is the authoritative owner
    for control.  Canonical pending/terminal records remain the fallback when the
    invocation has already settled.
    """
    records = tuple(
        item
        for item in (*state.pending_operation_records, *state.terminal_operation_records)
        if operation_control_action_id(item.ref, state.run_id) == target_action_id
    )
    ranked: list[tuple[tuple[int, int, int], OperationRecord]] = []
    for record in records:
        owner = _original(runtime, record, action_id=target_action_id)
        if owner is None:
            continue
        ranked.append(
            (
                (owner.ticket.token, int(not owner.returned), int(record.ref.status == "pending")),
                record,
            )
        )
    if ranked:
        return (max(ranked, key=lambda item: item[0])[1],)
    pending = tuple(item for item in records if item.ref.status == "pending")
    return pending[-1:] or records[-1:]


def control_operation(
    runtime: AgentRuntime, run_id: str, decision: AgentDecision, group_id: str
) -> Mapping[str, object]:
    """Execute one Agent-requested control, with the ordinary Action budget and current gate."""
    target = decision.require_payload(OperationControlPayload).target_action_id
    snapshot = runtime._state_port.load(run_id)
    state = snapshot.state
    record = next(iter(_control_records(runtime, state, target)), None)
    if record is None or runtime._control.snapshot(run_id).blocked:
        return _control_receipt(
            runtime, run_id, record, {"target_action_id": target, "disposition": "rejected"}
        )
    if state.control_calls >= state.controls.max_control_calls:
        return _control_receipt(
            runtime, run_id, record, {"target_action_id": target, "disposition": "budget_exhausted"}
        )
    runtime._state_port.apply(
        run_id,
        RunChanges((CountControlCall(),), now_iso()),
        expected_revision=snapshot.state_revision,
    )
    if record.ref.kind == "delegation":
        child_disposition = _control_child(
            runtime,
            record.ref,
            "query" if decision.kind == "query_operation" else "stop",
            decision.reason,
        )
        return _control_receipt(
            runtime,
            run_id,
            record,
            {
                "target_action_id": target,
                "original_operation_id": record.ref.operation_id,
                "disposition": child_disposition,
            },
        )
    original = _original(runtime, record, action_id=target)
    if original is None:
        return _control_receipt(
            runtime, run_id, record, {"target_action_id": target, "disposition": "canonical"}
        )
    disposition, control_id = _run_agent_control(
        runtime, original, decision, group_id, state.controls.call_timeout_s
    )
    return _control_receipt(
        runtime,
        run_id,
        record,
        {
            "target_action_id": target,
            "disposition": disposition,
            "original_operation_id": record.ref.operation_id,
            "control_id": control_id,
        },
    )


def _control_child(
    runtime: AgentRuntime,
    operation: OperationRef,
    kind: Literal["stop", "query"],
    reason: str | None,
) -> Literal["requested", "queried"]:
    """Control the child owner after its creation call has transferred responsibility."""
    if kind == "stop":
        try:
            runtime.cancel(operation.target_id, reason=reason)
        except KeyError as error:
            if error.args != (operation.target_id,):
                raise
            # The prepared Start can finish its refusal after the caller selected this target.
            record = runtime._state_port.read_operation(operation.run_id, operation.operation_id)
            if (
                record is None
                or record.ref.kind != "delegation"
                or record.ref.target_id != operation.target_id
                or record.ref.status == "pending"
            ):
                raise
        return "requested"
    runtime._run_message_pump.notify()
    return "queried"


def _run_agent_control(
    runtime: AgentRuntime,
    original: InvocationReference,
    decision: AgentDecision,
    group_id: str,
    timeout_s: float,
) -> tuple[str, str]:
    """Wait within the Action budget while the original worker retains actual I/O."""
    kind: Literal["query", "stop"] = "query" if decision.kind == "query_operation" else "stop"
    group = runtime._state_port.read_group(original.ticket.run_id, group_id)
    if group is None:
        raise ValueError("Control requires its original governed group.")
    index = next(index for index, item in enumerate(group.effective_decisions) if item == decision)
    control_id = (
        stop_control_id(original)
        if kind == "stop"
        else f"query:{decision_action_id(group_id, index)}"
    )
    future = runtime._work.submit_call(
        kind,
        control_id,
        partial(
            call_original_control,
            runtime,
            original.ticket.call_id,
            control_id,
            kind=kind,
            reason=decision.reason,
            phase_by_return=kind == "stop" and stop_phase_depends_on_return(original),
        ),
        run_id=original.ticket.run_id,
    )
    try:
        returned = future.result(timeout=timeout_s)
        if returned is None:
            disposition = "pending"
        elif returned == "rejected":
            disposition = "not_dispatched"
        elif isinstance(returned, str):
            disposition = returned
        else:
            raise TypeError("Original control worker returned an invalid disposition.")
    except TimeoutError:
        disposition = "timed_out"
    return disposition, control_id


def _control_receipt(
    runtime: AgentRuntime,
    run_id: str,
    original: OperationRecord | None,
    response: Mapping[str, object],
) -> Mapping[str, object]:
    """Read the final canonical record and its Run revision in one storage snapshot."""
    reads = RunReadSet(operation_ids=(original.ref.operation_id,)) if original else RunReadSet()
    facts = runtime._state_port.read_facts(run_id, reads)
    record = facts.operations.get(original.ref.operation_id) if original else None
    diagnostic = {
        "failed": "operation.control.failed",
        "timed_out": "operation.control.timeout",
        "budget_exhausted": "operation.control.budget_exhausted",
    }.get(str(response["disposition"]))
    evidence: dict[str, object] = {}
    if record is not None:
        if record.ref.kind == "tool":
            evidence = {"software_invocation_exited": record.software_invocation_exited}
        else:
            evidence = {"outcome": record.outcome, "stop_confirmed": record.stop_confirmed}
    return {
        **response,
        **evidence,
        "canonical_status": record.ref.status if record else None,
        "canonical_revision": facts.revision,
        "canonical_updated_at": record.ref.updated_at if record else None,
        "changed": record != original,
        "diagnostic": to_json_dict(
            runtime_error(diagnostic, "Operation control did not obtain a confirmed owner result.")
        )
        if diagnostic
        else None,
    }


def submit_effect_verification(
    runtime: AgentRuntime,
    root_id: str,
    association: RecoveryHumanVerification,
    *,
    generation: int,
    deadline_at: str,
) -> None:
    """Prepare the original owner and atomic intent before queueing the actual Human call."""
    if (original := _find_verification(runtime, root_id, association)) is not None and (
        original.dispatched or original.sealed
    ):
        return
    prepared = runtime._state_port._writer.call(
        root_id,
        partial(
            _prepare_verification,
            runtime,
            root_id,
            association,
            generation=generation,
            deadline_at=deadline_at,
        ),
    )
    if prepared is not None:
        invocation, request = prepared
        runtime._work.submit_call(
            "verification",
            association.request_id,
            partial(_submit_verification, runtime, invocation, request, deadline_at),
            run_id=root_id,
        )


def _find_verification(
    runtime: AgentRuntime, root_id: str, association: RecoveryHumanVerification
) -> InvocationReference | None:
    return next(
        (
            item
            for item in runtime._control.calls.invocations(root_id)
            if item.request.operation_id == association.operation_id
        ),
        None,
    )


def _prepare_verification(
    runtime: AgentRuntime,
    root_id: str,
    association: RecoveryHumanVerification,
    *,
    generation: int,
    deadline_at: str,
) -> tuple[PreparedInvocation, HumanTaskRequest] | None:
    from lagrange_os.runtime.operations.invocations import prepare_execution

    target = association.target
    for current in runtime._state_port.read_facts(root_id).header.recovery_verifications:
        if current.kind == association.kind and (
            current.target.run_id,
            current.target.operation_id,
            current.target.dispatch_epoch,
            current.target.device_id,
        ) == (target.run_id, target.operation_id, target.dispatch_epoch, target.device_id):
            if current != association:
                return None
            break
    if association.generation != generation or association.deadline_at != deadline_at:
        raise ValueError("Verification must retain its original generation and deadline.")
    existing = _find_verification(runtime, root_id, association)
    local = runtime._control.snapshot(root_id)
    if local.cleanup_settled or now_iso() >= deadline_at:
        if existing is not None:
            _expire_verification(runtime, existing.ticket)
        return None
    provider = runtime._components[root_id].human_task_provider
    if provider is None:
        return None
    from lagrange_os.runtime.recovery.effect_verification import effect_association_current

    if not effect_association_current(runtime, root_id, association):
        return None
    payload: dict[str, object] = {
        "generation": generation,
        "target_run_id": target.run_id,
        "target_operation_id": target.operation_id,
        "device_id": target.device_id,
        "dispatch_epoch": target.dispatch_epoch,
        "target_digest": association.target_digest,
        "fence_revision": association.fence_revision,
        "question": association.question,
        "options": target.effect_options,
    }
    request = HumanTaskRequest(
        request_id=association.request_id,
        operation_id=association.operation_id,
        kind="effect_verification",
        run_id=root_id,
        reason=association.question or "旧任务已终止且不会自动恢复",
        payload=payload,
        correlation_id=association.request_id,
        deadline_at=deadline_at,
    )
    if existing is not None:
        owner = existing.request.control_handle
        if (
            existing.dispatched
            or existing.sealed
            or not isinstance(owner, InvocationOwner)
            or owner.receipt is None
        ):
            return None
        prepared = PreparedInvocation(existing.ticket, owner, owner.receipt, None, None, None)
    else:
        record = runtime._state_port.read_operation(root_id, association.operation_id)
        if record is not None and record.ref.status != "pending":
            return None
        operation = (
            record.ref
            if record is not None
            else OperationRef.pending(
                operation_id=association.operation_id,
                run_id=root_id,
                kind="human_task",
                operation_name=association.kind,
                target_id=association.request_id,
                idempotency_key=association.request_id,
            )
        )
        prepared = prepare_execution(
            runtime,
            root_id,
            operation.operation_id,
            operation,
            request=to_json_dict(request),
            control_handle=provider,
            verification=association,
        )
    if prepared.owner.verification_timer is None:
        delay = max(
            0.0, (parse_iso(deadline_at, "verification.deadline_at") - now()).total_seconds()
        )
        timer = Timer(delay, _expire_verification, (runtime, prepared.ticket))
        timer.daemon = True
        prepared.owner.verification_timer = timer
        timer.start()
    return prepared, request


def _expire_verification(runtime: AgentRuntime, ticket: InvocationTicket) -> None:
    from lagrange_os.runtime.operations.cancellation import _stop_original

    original = runtime._control.calls.seal_invocation(ticket, verification_finished=True)
    if original is None:
        return
    control_id = stop_control_id(original)
    try:
        runtime._work.submit_call(
            "stop",
            control_id,
            partial(
                _stop_original,
                runtime,
                original,
                control_id,
                "Effect verification deadline expired.",
            ),
            run_id=ticket.run_id,
        )
    except (BufferError, RuntimeError):
        # The next cleanup/probe pass sees the same sealed original and retries its Stop.
        return


def _submit_verification(
    runtime: AgentRuntime, prepared: PreparedInvocation, request: HumanTaskRequest, deadline_at: str
) -> None:
    from lagrange_os.harness.governance.human_tasks import HumanTaskResponse
    from lagrange_os.runtime.operations.invocations import entered_execution, retire_undispatched

    try:
        if now_iso() >= deadline_at:
            retire_undispatched(runtime, prepared.ticket)
            return
        operation = prepared.owner.operation
        provider = cast(HumanTaskProvider | None, prepared.owner.provider)
        assert operation is not None and provider is not None
        with entered_execution(runtime, prepared) as invocation:
            if invocation is None:
                return
            try:
                response = provider.submit_task(request, results=invocation.reporter(operation))
                if (
                    not isinstance(response, HumanTaskResponse)
                    or response.operation_id != operation.operation_id
                ):
                    raise ValueError(
                        "Human provider changed its original verification task identity."
                    )
            except Exception as error:
                # The entered original owns its failed return, including a lost ACK
                # after a successful callback. This finite work item has finished;
                # it must not retain a second failed submission responsibility.
                runtime._diagnostics.emit(
                    request.run_id,
                    "verification_submit_failed",
                    {
                        "operation_id": operation.operation_id,
                        "error_type": type(error).__name__,
                    },
                )
                return
            if response.outcome is not None:
                invocation.reporter(operation).report(response.outcome)
            invocation.settle_return(None, OperationRecord(operation))
    except (RunEvidencePending, RunRevisionConflict):
        # Both normal return and context exit retain the exact acceptance first.
        # Its fact confirmation resumes recovery without another Human submission.
        return
