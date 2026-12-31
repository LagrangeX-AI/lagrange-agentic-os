"""One source-evidence acceptance path for push, real return, query and Stop."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from functools import partial
from time import monotonic, sleep
from typing import TYPE_CHECKING, Literal

from lagrange_os.common.contract_copy import UnsupportedCopyProtocol, copy_contract_input
from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.operation_evidence import DeviceCloseEvidence, DeviceStopEvidence
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
    apply_device_stop_evidence,
    apply_operation_update,
    operation_outcome_is_authoritative,
)
from lagrange_os.harness.operations.results import OperationResultReceipt
from lagrange_os.harness.operations.runtime import emit_operation_receipt
from lagrange_os.harness.session.facts import (
    ApplyOperationUpdate,
    RunChanges,
    RunReadSet,
)
from lagrange_os.harness.session.planning import responsibility_identity
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunHandle
from lagrange_os.harness.session.state_port import (
    RunEvidencePending,
    RunMutationResult,
    RunRevisionConflict,
)
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control import AcceptanceTicket, ResultBindingRetired
from lagrange_os.runtime.control.run_writes import RetryRunWrite
from lagrange_os.runtime.runs.state.inbox import (
    allows_retired_device_evidence,
    allows_retired_device_stop,
    callback_message,
)
from lagrange_os.runtime.storage import StorageError

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime

_LOGGER = get_structured_logger(__name__)

EvidenceMode = Literal["remote", "local_uncertainty", "retained_stop"]


def report_operation_status(
    runtime: AgentRuntime,
    update: OperationStatusUpdate,
    *,
    call_id: str | None = None,
    bound_device: bool = False,
    query_read: OperationRef | None = None,
) -> OperationResultReceipt:
    """Append new evidence in PG order or confirm an already applied approval."""
    try:
        update = copy_contract_input(update)
    except UnsupportedCopyProtocol as error:
        raise RuntimeContractError("runtime.state.unsupported_copy_protocol", str(error)) from error
    try:
        if (
            update.kind == "approval"
            and query_read is None
            and runtime._run_message_pump.approval_was_applied(update)
        ):
            runtime._control.calls.validate_reporter(update.run_id, call_id)
            return _confirm_stored_result(runtime, update)
        guard = runtime._control.calls.begin_report_append(update.run_id, call_id)
    except ResultBindingRetired:
        if bound_device:
            current = _stored_operation(runtime, update)
            if current is not None:
                record, _ = current
                if (
                    allows_retired_device_evidence(record, update)
                    and apply_operation_update(record, update).status == "applied"
                ):
                    return _append_operation_status(runtime, update)
        return _confirm_stored_result(runtime, update)
    try:
        return _append_operation_status(runtime, update, query_read=query_read)
    finally:
        runtime._control.calls.release_exec_guard(guard)
        runtime._state_port._notify_input_settled(update.run_id)


def _append_operation_status(
    runtime: AgentRuntime, update: OperationStatusUpdate, *, query_read: OperationRef | None = None
) -> OperationResultReceipt:
    payload = to_json_dict(update)
    kind = "operation_update"
    if query_read is not None:
        kind = "device_query_read"
        payload = {"update": payload, "operation": to_json_dict(query_read)}
    entry = runtime._state_port.append_inbox(callback_message(update.run_id, kind, payload))
    if entry.status == "pending":
        return OperationResultReceipt("pending", None, None)
    if entry.status == "rejected":
        return OperationResultReceipt("rejected", None, None)
    return _confirm_stored_result(runtime, update)


def receive_device_stop(
    runtime: AgentRuntime, operation: OperationRef, proof: DeviceStopEvidence | DeviceCloseEvidence
) -> OperationResultReceipt:
    """Append the live context's separate physical Stop proof to the same Inbox."""
    rejected = OperationResultReceipt("rejected", None, None)
    run_id, operation_id = operation.run_id, operation.operation_id
    try:
        guard = runtime._control.calls.begin_report_append(run_id, None)
    except ResultBindingRetired:
        current = runtime._state_port.read_operation(run_id, operation_id)
        if current is None:
            return rejected
        eligible = allows_retired_device_stop(current, operation, proof)
        if (
            isinstance(proof, DeviceStopEvidence)
            and not eligible
            and proof not in (current.verified_stop, current.deferred_stop)
        ):
            return rejected
        transition = apply_device_stop_evidence(current, operation, proof)
        if transition.status == "duplicate":
            return OperationResultReceipt("duplicate", current, None)
        if transition.status != "applied" or not eligible:
            return rejected
        guard = None
    try:
        entry = runtime._state_port.append_inbox(
            callback_message(
                run_id,
                "close_device_stop" if isinstance(proof, DeviceCloseEvidence) else "device_stop",
                {"operation": to_json_dict(operation), "proof": to_json_dict(proof)},
            )
        )
    finally:
        if guard is not None:
            runtime._control.calls.release_exec_guard(guard)
            runtime._state_port._notify_input_settled(run_id)
    if entry.status == "pending":
        return OperationResultReceipt("pending", None, None)
    if entry.status == "rejected":
        return rejected
    facts = runtime._state_port.read_facts(run_id, RunReadSet(operation_ids=(operation_id,)))
    record = facts.operations[operation_id]
    if (
        record is None
        or isinstance(proof, DeviceStopEvidence)
        and (
            record.source_evidence is None or record.source_evidence.revision < proof.final_revision
        )
    ):
        return OperationResultReceipt("pending", None, None)
    if apply_device_stop_evidence(record, operation, proof).status != "duplicate":
        return rejected
    return OperationResultReceipt("duplicate", record, facts.revision)


def _confirm_stored_result(
    runtime: AgentRuntime,
    update: OperationStatusUpdate,
) -> OperationResultReceipt:
    """Recheck the current Operation for a lost ACK without admitting another write."""
    rejected = OperationResultReceipt("rejected", None, None)
    stored = _stored_operation(runtime, update)
    if stored is None:
        return rejected
    record, revision = stored
    disposition = apply_operation_update(record, update).status
    if disposition not in {"duplicate", "stale"}:
        return rejected
    return OperationResultReceipt(disposition, record, revision)


def _stored_operation(
    runtime: AgentRuntime, update: OperationStatusUpdate
) -> tuple[OperationRecord, int] | None:

    def storage_available() -> bool:
        return any(
            item.resource_id == runtime._storage_resource_id and not item.sealed and not item.closed
            for item in runtime._control.resources.snapshot()
        )

    if not storage_available():
        return None
    try:
        facts = runtime._state_port.read_facts(
            update.run_id,
            RunReadSet(operation_ids=(update.operation_id,)),
        )
    except KeyError as error:
        if error.args == (update.run_id,):
            return None
        raise
    except RuntimeError:
        # Close may claim storage between the availability check and the real
        # read reservation. Other read failures must keep their actual meaning.
        if not storage_available():
            return None
        raise
    record = facts.operations[update.operation_id]
    return None if record is None else (record, facts.revision)


def accept_control_return(
    runtime: AgentRuntime,
    update: OperationStatusUpdate,
    *,
    acceptance: AcceptanceTicket,
) -> None:
    """Order one actual Query or Stop return behind callbacks the source already appended."""
    port = runtime._state_port
    retry_delay = 0.05
    released = False

    def transfer() -> None:
        nonlocal released, retry_delay
        port._writer.retry_timeout(retry_delay, started_at=started_at)
        try:
            entry = port.append_inbox(original)
        except (StorageError, OSError, TimeoutError) as error:
            if isinstance(error, StorageError) and error.code not in {
                "storage_timeout",
                "backend_unavailable",
            }:
                raise
            # The stable Inbox key makes the original safe to replay after a lost append ACK.
            sleep(port._writer.retry_timeout(retry_delay, started_at=started_at))
            retry_delay = min(retry_delay * 2, 2.0)
            raise RetryRunWrite from error
        runtime._control.calls.release_exec_guard(acceptance)
        released = True
        try:
            runtime._run_message_pump.consume_through(entry)
        except (RunEvidencePending, RunRevisionConflict):
            return  # The persisted Inbox owns its outstanding settlement.

    try:
        original = callback_message(update.run_id, "operation_update", to_json_dict(update))
        started_at = monotonic()
        port._writer.call(update.run_id, transfer)
    finally:
        if not released:
            runtime._control.calls.release_exec_guard(acceptance)


def commit_operation_update(
    runtime: AgentRuntime,
    update: OperationStatusUpdate,
    *,
    acceptance: AcceptanceTicket | None = None,
    reject_conflict: bool = False,
) -> RunMutationResult:
    """Recompute one original provider patch inside its canonical atomic candidate."""
    return _accept_update(runtime, update, acceptance, reject_conflict=reject_conflict)


def _accept_update(
    runtime: AgentRuntime,
    update: OperationStatusUpdate,
    acceptance: AcceptanceTicket | None = None,
    *,
    reject_conflict: bool = False,
    mode: EvidenceMode = "remote",
) -> RunMutationResult:
    changes = RunChanges((ApplyOperationUpdate(update, reject_conflict, mode),), now_iso())
    port = runtime._state_port
    if acceptance is None:
        result = port._apply(
            update.run_id, changes, expected_revision=None, capture=False, skip_noop=True
        )
        assert isinstance(result.receipt, RunMutationResult)
        mutation = result.receipt
    else:
        mutation = port.apply_invocation_return(
            update.run_id, changes, acceptance=acceptance, skip_noop=True
        )
    publish_received_commit(runtime, mutation)
    return mutation


def _received_commit_actions(
    runtime: AgentRuntime,
    mutation: RunMutationResult,
    *,
    responsibility_changed: bool,
    inbox: bool,
) -> tuple[Callable[[], object], ...]:
    from lagrange_os.runtime.runs.cleanup import resume_run_cleanup
    from lagrange_os.runtime.runs.control_input import sync_control_input
    from lagrange_os.runtime.runs.retirement import retire_settled_subtree_chain

    actions: tuple[Callable[[], object], ...] = (
        (
            lambda: runtime._recovery.operation_fact_changed(
                mutation.run_id, tuple(record for _, record in mutation.operation_changes)
            ),
        )
        + tuple(
            partial(emit_operation_receipt, runtime._diagnostics, record)
            for _, record in mutation.operation_changes
        )
        + tuple(
            partial(retire_settled_subtree_chain, runtime, record.ref.target_id)
            for _, record in mutation.operation_changes
            if record.ref.kind == "delegation" and record.ref.status != "pending"
        )
        + (
            lambda: runtime._components[mutation.run_id].notify_record_delivery(mutation.run_id),
            lambda: resume_run_cleanup(runtime, mutation.run_id),
        )
    )
    # The Inbox owner already schedules the exact confirmed planning revision.
    if not inbox or (
        responsibility_changed
        and mutation.before.planning_input_revision == mutation.after.planning_input_revision
    ):
        actions += (lambda: sync_control_input(runtime, mutation.run_id, mutation.after),)
    return actions


def publish_received_commit(
    runtime: AgentRuntime,
    mutation: RunMutationResult,
    *,
    acceptance: AcceptanceTicket | None = None,
    inbox: bool = False,
) -> None:
    """Notify independent owners after storage confirmation, keeping the original delivery
    tickets.
    """
    if inbox:
        local = runtime._control.find_snapshot(mutation.run_id)
        if local is None or local.cleanup_settled:
            # The detached inbox can retire its exact fence, never reawaken the Run.
            if any(
                record.ref.device_id is not None
                and (lease := runtime._control.devices.device_snapshot(record.ref.device_id))
                and lease.run_id is None
                and lease.fenced_operation == (mutation.run_id, record.ref.operation_id)
                for _, record in mutation.operation_changes
            ):
                runtime._recovery.submit(runtime.runtime_instance_id)
            return
    for _, record in mutation.operation_changes:
        ref = record.ref
        runtime._control.incoming.record_operation_evidence(
            mutation.run_id,
            ref.operation_id,
            committed_revision=mutation.after_revision,
            source_revision=record.source_evidence.revision if record.source_evidence else None,
            error_digest=stable_json_hash(to_json_dict(record.error)) if record.error else None,
            device_id=ref.device_id,
            dispatch_epoch=ref.dispatch_epoch,
            stopped_business_failure=(
                ref.status == "failed"
                and record.settlement_basis
                in {"provider", "local_precheck_rejected", "remote_not_accepted"}
                and record.outcome == "none"
                and record.error is not None
            ),
        )
    # A writer cannot prove its own queue idle. The notified Recovery owner will
    # recheck the exact canonical revision after this job has left its lane.
    responsibility_changed = not runtime._state_port._writer.owns(
        mutation.run_id
    ) and settle_confirmed_invocations(
        runtime, mutation.run_id, mutation.operations, source_revision=mutation.after_revision
    )
    actions = (
        _received_commit_actions(
            runtime, mutation, responsibility_changed=responsibility_changed, inbox=inbox
        )
        if mutation.changed or responsibility_changed
        else ()
    )
    failure: Exception | None = None
    for action in actions:
        try:
            action()
        except Exception as error:
            failure = failure or error
    if failure is not None:
        try:
            _LOGGER.error(
                "Confirmed result notification remains pending.",
                extra=structured_log_extra(
                    run_id=mutation.run_id,
                    commit_id=mutation.commit_id,
                    input_revision=mutation.after.planning_input_revision,
                    error_type=type(failure).__name__,
                ),
            )
        except Exception:
            return  # Diagnostic failure cannot replace the confirmed original receipt.


def settle_confirmed_invocations(
    runtime: AgentRuntime,
    run_id: str,
    operations: Mapping[str, OperationRecord | None],
    *,
    source_revision: int,
) -> bool:
    """Release only actual returns whose canonical original responsibility is settled."""
    from lagrange_os.runtime.operations.invocations import InvocationOwner
    from lagrange_os.runtime.recovery.fences import prepare_physical_guard

    guard_fn: Callable[[Callable[[], bool]], bool] | None = None

    def guard(action: Callable[[], bool]) -> bool:
        nonlocal guard_fn
        if guard_fn is None:
            guard_fn = prepare_physical_guard(runtime, ((run_id, source_revision),))
        return guard_fn(action)

    changed = False
    for original in runtime._control.calls.invocations(run_id):
        operation_id = original.request.operation_id
        if operation_id is None:
            continue  # Synchronous/computation return ports own their exact Action receipt.
        record = operations.get(operation_id)
        if record is None:
            continue
        if original.request.kind == "verification" and record.ref.status not in {
            "pending",
            "unknown",
        }:
            owner = original.request.control_handle
            if isinstance(owner, InvocationOwner) and owner.verification_timer is not None:
                owner.verification_timer.cancel()
        if (
            record.ref.device_id is not None
            and original.request.device_id == record.ref.device_id
            and original.request.dispatch_epoch == record.ref.dispatch_epoch
        ):
            if runtime._control.snapshot(run_id).terminal_committed:
                # Run cancellation alone cannot transfer a live command or its Stop.
                # Runtime shutdown seals dispatch and owns the binding close separately.
                if not runtime._control.is_closing and (
                    record.ref.status == "pending" or not original.returned
                ):
                    continue
                with ExitStack() as release_workers:
                    detached = guard(
                        partial(
                            runtime._control.abandoned.detach_invocation,
                            original.ticket,
                            release_workers,
                        )
                    )
                if detached:
                    changed = True
                    if runtime._control.is_closing:
                        runtime._device_resources.notify_cleanup_progress(record.ref.device_id)
                continue
        if not original.returned:
            continue
        if record.ref.kind == "delegation":
            transferred = guard(
                partial(
                    runtime._control.calls.settle_invocation,
                    original.ticket,
                    source_revision=source_revision,
                )
            )
            if not transferred:
                continue
            changed = True
            continue
        if record.ref.status == "pending" or responsibility_identity(record) is not None:
            continue
        settle = runtime._control.calls.settle_invocation
        action = partial(
            settle,
            original.ticket,
            source_revision=source_revision,
            retain_reporter=(
                original.request.device_id is not None and not _device_final_report_received(record)
            ),
        )
        released = guard(action)
        if released:
            changed = True
            if original.request.device_id is not None:
                runtime._device_resources.publish_status(original.request.device_id)
                if runtime._control.is_closing:
                    runtime._device_resources.notify_cleanup_progress(original.request.device_id)
    return changed


def _device_final_report_received(record: OperationRecord) -> bool:
    """A confirmed final receipt ends reporting even if the effect still needs review."""
    if record.settlement_basis in {"local_precheck_rejected", "remote_not_accepted"}:
        return True
    return record.settlement_basis == "provider" and (
        operation_outcome_is_authoritative(record)
        or (
            record.source_evidence is not None and record.source_evidence.terminal_confirmed is True
        )
    )


def settle_current_invocations(runtime: AgentRuntime, run_id: str) -> bool:
    """Recheck retained actual returns against one bounded current fact read.

    A competing commit can invalidate a result's first release proof. Its ACK
    funds this finite pass; Control still checks the exact current revision and
    outstanding original acceptances/controls before releasing resource use.
    """
    operation_ids = tuple(
        dict.fromkeys(
            original.request.operation_id
            for original in runtime._control.calls.invocations(run_id)
            if (original.returned or original.request.device_id is not None)
            and original.request.operation_id is not None
        )
    )
    returned = runtime._control.calls.recorded_returns(run_id)
    if not operation_ids and not returned:
        return False
    port = runtime._state_port
    changed = False
    expected_revision: int | None = None
    if operation_ids:
        facts = port.read_facts(run_id, RunReadSet(operation_ids=operation_ids))
        changed = settle_confirmed_invocations(
            runtime, run_id, facts.operations, source_revision=facts.revision
        )
        expected_revision = facts.revision
    if not returned:
        return changed
    # Recorded returns without an Operation or device settle on the same Run
    # evidence as their immediate release path. Physical Operations above still
    # require the Runtime-wide evidence in addition to their Run revision.
    evidence = port.physical_evidence((run_id,))
    if evidence is None:
        return changed
    revision = evidence[1][0][1]
    if expected_revision is not None and revision != expected_revision:
        return changed
    for ticket in returned:
        released = port._writer.use_idle_proof(
            evidence[0],
            partial(runtime._control.calls.settle_invocation, ticket, source_revision=revision),
        )
        changed |= released is True
    return changed


def settle_actual_invocations(runtime: AgentRuntime, run_id: str) -> None:
    """Settle eligible actual invocations against canonical evidence."""
    from lagrange_os.runtime.operations.invocations import (
        notify_invocation_return,
        retire_undispatched,
    )

    for original in runtime._control.calls.invocations(run_id):
        if original.sealed and not original.dispatched:
            retire_undispatched(runtime, original.ticket, defer_approval=True)
    if settle_current_invocations(runtime, run_id):
        notify_invocation_return(runtime, run_id)


def commit_device_local_uncertainty(
    runtime: AgentRuntime,
    operation: OperationRef,
    diagnostic: StructuredError,
    *,
    acceptance: AcceptanceTicket,
) -> OperationRecord:
    """Accept an actual call's missing evidence without modifying any provider watermark."""
    calls = runtime._control.calls
    try:
        if acceptance.run_id != operation.run_id or acceptance.call_id is None:
            raise ValueError("Local uncertainty requires its original actual-call acceptance.")
        original = next(
            (
                item
                for item in calls.invocations(operation.run_id)
                if item.ticket.call_id == acceptance.call_id
            ),
            None,
        )
        if original is None or original.request.operation_id != operation.operation_id:
            raise ValueError("Local uncertainty changed its original execution identity.")
        update = OperationStatusUpdate(
            operation.run_id,
            operation.operation_id,
            operation.kind,
            "unknown",
            dispatch_epoch=operation.dispatch_epoch,
            idempotency_key=operation.idempotency_key,
            updated_at=now_iso(),
        )
        mutation = _accept_update(runtime, update, acceptance, mode="local_uncertainty")
    except BaseException:
        calls.finish_acceptance(acceptance, disposition="rejected")
        raise
    # The diagnostic is observation failure, never a replacement provider error.
    runtime._diagnostics.emit(
        operation.run_id,
        "operation_observation_failed",
        {
            "operation_id": operation.operation_id,
            "error_code": diagnostic.code,
        },
    )
    record = mutation.operations[operation.operation_id]
    assert record is not None
    return record


def commit_retained_operation_stop(
    runtime: AgentRuntime,
    update: OperationStatusUpdate,
    *,
    generation: int,
) -> RunMutationResult:
    """Normalize only retained stop evidence under the current Recovery generation."""
    local = runtime._control.snapshot(update.run_id)
    if local.generation != generation or not local.recovery_blocked:
        raise RuntimeContractError("recovery.generation.stale", "Recovery authority changed.")
    return _accept_update(
        runtime,
        update,
        mode="retained_stop",
    )


def mark_unresolved_operations_unknown(
    runtime: AgentRuntime,
    *,
    run_id: str,
    operation_ids: frozenset[str],
    generation: int,
    error_code: str,
    error_message: str,
) -> None:
    """Record explicit recovery exhaustion without fabricating source or physical stop facts."""
    local = runtime._control.snapshot(run_id)
    if local.generation != generation or not local.recovery_blocked:
        return
    ordered_ids = tuple(sorted(operation_ids))
    operations = runtime._state_port.read_operations_batch(run_id, ordered_ids)
    for operation_id in ordered_ids:
        record = operations.get(operation_id)
        if record is None or record.ref.status != "pending" or record.ref.kind == "delegation":
            continue
        ref = record.ref
        _accept_update(
            runtime,
            OperationStatusUpdate(
                ref.run_id,
                ref.operation_id,
                ref.kind,
                "unknown",
                dispatch_epoch=ref.dispatch_epoch,
                updated_at=now_iso(),
            ),
            mode="local_uncertainty",
        )
        runtime._diagnostics.emit(
            run_id,
            "operation_observation_failed",
            {
                "operation_id": operation_id,
                "error_code": error_code,
                "message": error_message,
            },
        )


def resume_if_unblocked(runtime: AgentRuntime, run_id: str) -> RunHandle:
    """Request an ordinary yield; Recovery always uses its independent event worker."""
    local = runtime._control.find_snapshot(run_id)
    if local is None:
        return runtime._require_run(run_id)
    if local.recovery_blocked and not runtime._control.is_diagnostic_run(run_id):
        runtime._recovery.submit(local.root_run_id)
    elif runtime._control.execution_permitted(run_id):
        current = runtime._state_port.read_control(run_id)
        if current.status not in TERMINAL_RUN_STATUSES and current.planning_eligibility in {
            "plan",
            "resume_approval",
            "exhausted",
            "no_progress",
        }:
            return runtime._submit_run(run_id, wait=True)
    return runtime._require_run(run_id)
