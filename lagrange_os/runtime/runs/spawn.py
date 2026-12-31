"""Parent-owned child dispatch and durable cancellation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.errors import StructuredError
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.serialization import from_json_dict, to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.harness.orchestration.sub_agents import DelegateRequest
from lagrange_os.harness.session.facts import (
    RetireUndispatchedOperation,
    RetireUnissuedDecisions,
    RunChange,
    RunChanges,
    RunReadSet,
)
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES
from lagrange_os.harness.session.state_port import RunMutationResult
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime
    from lagrange_os.runtime.runs.state.port import RunStatePortImpl


def spawn_message(
    intent: storage.DispatchIntent, mutation: RunMutationResult
) -> tuple[storage.RunOutboxMessage, ...]:
    """Freeze the governed Delegate request with its parent Operation and dispatch intent."""
    record = mutation.operations.get(intent.operation_id) if intent.operation_id else None
    if record is None or record.ref.kind != "delegation":
        return ()
    arguments = intent.effective_request.get("parameters")
    if not isinstance(arguments, Mapping) or intent.action_id is None:
        raise ValueError("Child spawn requires the original governed Action.")
    request = from_json_dict(
        {
            **arguments,
            "parent_run_id": mutation.run_id,
            "child_run_id": record.ref.operation_id,
            "trigger_action_id": intent.action_id,
            "timeout_s": intent.effective_request.get("timeout_s"),
        },
        DelegateRequest,
    )
    return (
        storage.RunOutboxMessage(
            f"spawn:{request.parent_run_id}:{request.trigger_action_id}",
            "spawn_child",
            request.parent_run_id,
            request.child_run_id,
            to_json_dict(request),
            trigger_action_id=request.trigger_action_id,
            owner_generation=intent.control_generation,
        ),
    )


def pending_spawns(
    port: RunStatePortImpl, parent_id: str, *, deadline: Deadline | None = None
) -> tuple[storage.RunOutboxEntry, ...]:
    """Return original dispatches whose child responsibility is still unresolved."""
    query = storage.ReadRunOutbox()
    rows: list[storage.RunOutboxEntry] = []
    while True:
        page = port._read(parent_id, query, deadline=deadline).value
        if not isinstance(page, tuple):
            raise TypeError("Expected a parent Outbox page.")
        for entry in page:
            if not isinstance(entry, storage.RunOutboxEntry):
                raise TypeError("Expected a Run Outbox entry.")
            if entry.message.kind == "spawn_child":
                rows.append(entry)
        if len(page) < query.limit:
            return tuple(rows)
        last = page[-1]
        assert isinstance(last, storage.RunOutboxEntry)
        query = replace(query, after=last.seq)


def revisit_spawns(runtime: AgentRuntime, root_id: str | None) -> bool:
    """Schedule reconciliation by original root without touching the current slot."""

    def checked(parent: str, _result: object) -> None:
        # The original writer may have held up the last cleanup or retirement proof.
        runtime._state_port._notify_cleanup_ready(parent)

    pending = runtime._control.spawns.pending(root_id)
    for parent in pending:
        port = runtime._state_port
        if port._control.spawns.reserve_check(parent):
            try:
                check = port._writer.submit(parent, partial(reconcile_spawn_writes, port, parent))
            except BaseException:
                port._control.spawns.finish_check(parent)
                raise
            check.add_done_callback(partial(checked, parent))
    return bool(pending)


def reconcile_spawn_writes(port: RunStatePortImpl, parent_id: str) -> None:
    """Recheck at dequeue, after all earlier writes on this parent."""
    assert port._writer.owns(parent_id)
    deadline = Deadline(port._call_timeout_s)
    try:
        originals = port._control.spawns.originals(parent_id)
        if not originals:
            return
        with port._query_use(parent_id):
            for original in originals:
                assert isinstance(original, storage.StorageCommit)
                port._resolve_write(original, partial(port._known_outcome, original))
        remaining = frozenset(
            row.message.target_run_id for row in pending_spawns(port, parent_id, deadline=deadline)
        )
        port._control.spawns.reconcile(parent_id, remaining)
    except (TimeoutError, OSError, storage.StorageError):
        return
    finally:
        port._control.spawns.finish_check(parent_id)


def settle_spawn_writes(
    port: RunStatePortImpl,
    request: storage.StorageCommit,
    mutation: RunMutationResult | None,
    result: storage.StorageCommitResult,
) -> None:
    """Release a parent's local obligation only after definitive rollback or refusal."""
    if result.status in {"not_committed", "conflict"}:
        for message in request.outbox:
            if message.kind == "spawn_child":
                port._control.spawns.finish(message.source_run_id, message.target_run_id)
    elif result.status == "committed" and request.outbox_updates and mutation is not None:
        for _, operation in mutation.operation_changes:
            if (
                operation.ref.kind == "delegation"
                and operation.settlement_basis == "local_not_dispatched"
            ):
                port._control.spawns.finish(mutation.run_id, operation.ref.operation_id)


def cancel_unclaimed_spawns(
    port: RunStatePortImpl, parent_id: str, changes: RunChanges, *, deadline: Deadline
) -> tuple[RunChanges, tuple[storage.RunOutboxUpdate, ...]]:
    """Retain not-dispatched evidence in the same transaction as the parent ending."""
    pending = tuple(
        entry
        for entry in pending_spawns(port, parent_id, deadline=deadline)
        if entry.status == "pending"
    )
    if not pending:
        return changes, ()
    loaded = port.read_operations_batch(parent_id, tuple(e.message.target_run_id for e in pending))
    return _retire_spawns(pending, loaded, changes)


def _retire_spawns(
    entries: tuple[storage.RunOutboxEntry, ...],
    loaded: Mapping[str, OperationRecord | None],
    changes: RunChanges,
    registered: frozenset[str] = frozenset(),
) -> tuple[RunChanges, tuple[storage.RunOutboxUpdate, ...]]:
    """Close the parent's queue together with the original undispatched Operations."""
    operations: list[RunChange] = []
    updates = []
    for entry in entries:
        child = entry.message.target_run_id
        if entry.status == "claimed" and child in registered:
            updates.append(storage.RunOutboxUpdate(entry.seq, "claimed", "delivered"))
            continue
        operation = loaded.get(child)
        if operation is None or operation.ref.kind != "delegation":
            raise ValueError("Pending child spawn has no original delegation Operation.")
        if entry.status == "pending":
            updates.append(storage.RunOutboxUpdate(entry.seq, "pending", "cancelled"))
        else:
            updates.append(storage.RunOutboxUpdate(entry.seq, "claimed", "rejected"))
        if operation.ref.status == "pending":
            operations.extend(_retire_child_intake(operation, close_group=True))
    return replace(changes, changes=(*operations, *changes.changes)), tuple(updates)


def _retire_child_intake(
    operation: OperationRecord, *, close_group: bool, error: StructuredError | None = None
) -> tuple[RunChange, ...]:
    """Retire the unclaimed child while retaining its independently entered parent Action."""
    group_id = operation.ref.decision_group_id
    if group_id is None or operation.ref.kind != "delegation":
        raise ValueError("Child intake requires its original parent delegation Action.")
    changes: tuple[RunChange, ...] = (RetireUndispatchedOperation(operation.ref, False, error),)
    if close_group:
        reason = error or runtime_error(
            "runtime.delegate.parent_unavailable", "Original parent closed before child intake."
        )
        changes = (*changes, RetireUnissuedDecisions((group_id,), reason))
    return changes


def _request(message: storage.RunOutboxMessage) -> DelegateRequest:
    request = from_json_dict(message.payload, DelegateRequest)
    if (request.parent_run_id, request.child_run_id, request.trigger_action_id) != (
        message.source_run_id,
        message.target_run_id,
        message.trigger_action_id,
    ):
        raise ValueError("Child spawn envelope changed its original request.")
    return request


def dispatch_spawn(runtime: AgentRuntime, entry: storage.RunOutboxEntry) -> None:
    """Consume a durable child request in two single-Run transactions."""
    from lagrange_os.runtime.runs.cancellation import cancel_run
    from lagrange_os.runtime.runs.children import (
        admit_diagnostic_child,
        create_child_run,
        register_spawned_child,
    )
    from lagrange_os.runtime.runs.cleanup import resume_run_cleanup

    port = runtime._state_port
    request = _request(entry.message)
    parent_id = request.parent_run_id
    claimed, mutation = port._writer.call(parent_id, partial(_claim_spawn, runtime, entry, request))
    if not claimed:
        if mutation is not None:
            port._notify_inbox_commit(mutation)
        resume_run_cleanup(runtime, parent_id)
        return
    try:
        register_spawned_child(runtime, request)
    except RuntimeContractError as error:
        if error.code not in {
            "runtime.delegate.identity_conflict",
            "runtime.delegate.target_unavailable",
        }:
            raise
        _reject_claimed(runtime, entry, error.code)
        return
    except storage.StorageError as error:
        if error.code not in {"constraint_conflict", "lineage_conflict", "identity_conflict"}:
            raise
        # Recheck the unique trigger after a competing durable registration.
        previous = port._read(
            parent_id, storage.ReadChildByTrigger(request.trigger_action_id)
        ).value
        if isinstance(previous, storage.RunRegistration) and previous.delegate == request:
            register_spawned_child(runtime, request)
        else:
            _reject_claimed(runtime, entry, error.code)
            return
    start_admitted = False
    # A retry can observe a child that has already finished after registration.
    if port.read_control(request.child_run_id).status not in TERMINAL_RUN_STATUSES:
        if not runtime._control.spawns.registration_open(parent_id):
            # Verify the original delegation before sending its registered child to cleanup.
            child_id = create_child_run(runtime, request)
            cancel_run(runtime, child_id, "Original parent closed.")
        else:
            start_admitted = admit_diagnostic_child(runtime, request)
    port._writer.call(parent_id, partial(_settle_spawn, port, parent_id, entry.seq))
    runtime._control.spawns.finish(parent_id, request.child_run_id)
    if start_admitted:
        runtime._resume_start(request.child_run_id)
    runtime._execution_report_delivery.notify(request.child_run_id)
    resume_run_cleanup(runtime, parent_id)


def _claim_spawn(
    runtime: AgentRuntime, original: storage.RunOutboxEntry, request: DelegateRequest
) -> tuple[bool, RunMutationResult | None]:
    """Order actual child admission against the parent's terminal transaction."""
    from lagrange_os.runtime.runs.children import verify_child_admission

    port = runtime._state_port
    run_id = request.parent_run_id
    local = runtime._control.find_snapshot(run_id)
    if local is None:
        return False, None
    selected = next((e for e in pending_spawns(port, run_id) if e.seq == original.seq), None)
    if selected is None:
        return False, None
    if selected.status == "claimed":
        return True, None
    facts_slice = port.read_facts(run_id)
    facts = facts_slice.control
    error = None
    close_group = True
    if (
        local.closing
        or local.ending_requested
        or local.terminal is not None
        or local.generation != original.message.owner_generation
        or facts.status in TERMINAL_RUN_STATUSES
    ):
        error = runtime_error("runtime.delegate.parent_unavailable", "Original parent closed.")
    elif local.recovery_blocked and not (
        runtime._control.is_diagnostic_run(run_id)
        or runtime._control.diagnostic_action_permitted(run_id, request.trigger_action_id)
    ):
        raise storage.StorageError("spawn_parent_blocked", "Child spawn awaits parent authority.")
    else:
        try:
            verify_child_admission(runtime, request)
        except RuntimeContractError as failure:
            error = runtime_error(failure.code, str(failure))
            close_group = False
    changes = RunChanges((), now_iso())
    if error is None:
        update = storage.RunOutboxUpdate(selected.seq, "pending", "claimed")
    else:
        operation = port.read_operation(run_id, request.child_run_id)
        if operation is None or operation.ref.kind != "delegation":
            raise ValueError("Original parent delegation Operation is missing.")
        changes = replace(
            changes, changes=_retire_child_intake(operation, close_group=close_group, error=error)
        )
        update = storage.RunOutboxUpdate(selected.seq, "pending", "cancelled", error.code)
    result = port._apply(
        run_id,
        changes,
        expected_revision=facts.state_revision,
        capture=False,
        outbox_updates=(update,),
        loaded_facts=facts_slice,
    )
    assert isinstance(result.receipt, RunMutationResult)
    return error is None, result.receipt if error is not None else None


def retire_revoked_spawns(
    port: RunStatePortImpl, parent: str, registered: frozenset[str], deadline: Deadline
) -> None:
    """Settle the old parent's queue under the confirmed root revocation."""
    entries = pending_spawns(port, parent, deadline=deadline)
    if not entries:
        return
    reads = RunReadSet(operation_ids=tuple(e.message.target_run_id for e in entries))
    facts = port.read_inbox_facts(parent, reads, deadline=deadline)
    changes, updates = _retire_spawns(
        entries, facts.operations, RunChanges((), now_iso()), registered
    )
    port.apply_detached(facts, changes, reads, outbox_updates=updates)


def _settle_spawn(port: RunStatePortImpl, run_id: str, seq: int) -> None:
    """Complete the dispatch only after durable child registration and actual intake handoff."""
    if not any(item.seq == seq for item in pending_spawns(port, run_id)):
        return
    port._apply(
        run_id,
        RunChanges((), now_iso()),
        expected_revision=None,
        capture=False,
        outbox_updates=(storage.RunOutboxUpdate(seq, "claimed", "delivered"),),
    )


def _reject_claimed(runtime: AgentRuntime, entry: storage.RunOutboxEntry, code: str) -> None:
    """Settle a proven intake refusal after checking the original persisted ownership."""
    from lagrange_os.runtime.runs.cleanup import resume_run_cleanup

    port = runtime._state_port
    parent, child = entry.message.source_run_id, entry.message.target_run_id

    def reject() -> RunMutationResult | None:
        if not any(
            row.seq == entry.seq and row.status == "claimed" for row in pending_spawns(port, parent)
        ):
            return None
        operation = port.read_operation(parent, child)
        if operation is None or operation.ref.kind != "delegation":
            raise ValueError("Refused spawn has no original parent Operation.")
        error = runtime_error(code, "Original child registration was refused.")
        result = port._apply(
            parent,
            RunChanges((RetireUndispatchedOperation(operation.ref, False, error),), now_iso()),
            expected_revision=None,
            capture=False,
            outbox_updates=(storage.RunOutboxUpdate(entry.seq, "claimed", "rejected", code),),
        )
        assert isinstance(result.receipt, RunMutationResult)
        return result.receipt

    mutation = port._writer.call(parent, reject)
    if mutation is not None:
        port._notify_inbox_commit(mutation)
    resume_run_cleanup(runtime, parent)
