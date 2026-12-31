"""Immutable originals assembled with a validated Run delta, never canonical tables."""

from collections.abc import Mapping

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.loop.signals import SignalPayload
from lagrange_os.harness.observability.execution_reporting import run_started_record
from lagrange_os.harness.observability.proposals import decision_record
from lagrange_os.harness.session.facts import RunFactChanges, RunFactSlice
from lagrange_os.harness.session.reporting import (
    ActionRecord,
    ExecutionRecord,
    LifecycleRecord,
    RunWaitRecord,
)
from lagrange_os.harness.session.state_port import RunMutationResult
from lagrange_os.runtime.contracts.execution import (
    ChildRunRegistration,
    RootRunRegistration,
)
from lagrange_os.runtime.runs.action_candidates import action_records
from lagrange_os.runtime.runs.state.reads import completed_cleanup
from lagrange_os.runtime.storage.contracts import (
    ComputationInput,
    OriginalRecord,
    OriginalRef,
    RunRegistration,
)


def registration_request(
    registration: RunRegistration,
) -> RootRunRegistration | ChildRunRegistration:
    """Project the exact external intake from the canonical accepted request."""
    header, spec = registration.header, registration.spec
    if header.parent_run_id is None:
        assert spec is not None
        return RootRunRegistration(
            f"{header.run_id}:register", header.run_id, spec.goal, spec.inputs, spec.external_run_id
        )
    assert header.trigger_action_id is not None
    intake = registration.delegate or spec
    assert intake is not None
    return ChildRunRegistration(
        f"{header.run_id}:register",
        header.run_id,
        header.parent_run_id,
        header.trigger_action_id,
        intake.goal,
        intake.inputs,
    )


def registration_originals(
    runtime_id: str, registration: RunRegistration, receivers: tuple[str, ...]
) -> tuple[OriginalRecord, ...]:
    """Retain original request, accepted lineage and lifecycle with registration itself."""
    run_id = registration.header.run_id
    lifecycle = LifecycleRecord(
        f"{run_id}:registered",
        runtime_id,
        run_id,
        "registered",
        1,
        registration.created_at,
        {
            "parent_run_id": registration.header.parent_run_id,
            "trigger_action_id": registration.header.trigger_action_id,
            "profile": registration.header.profile,
        },
    )
    originals: tuple[OriginalRecord, ...] = (
        OriginalRecord(OriginalRef("registration", 1, run_id), registration),
        OriginalRecord(
            OriginalRef("registration-request", 1, run_id),
            registration_request(registration),
            receivers,
        ),
        OriginalRecord(OriginalRef(lifecycle.record_id, 1, run_id), lifecycle),
    )
    if registration.header.status == "running":
        started = run_started_record(
            run_id=run_id, source_sequence=1, created_at=registration.created_at
        )
        originals += (
            OriginalRecord(OriginalRef(started.record_id, 1, run_id), started, receivers),
        )
    return originals


def mutation_originals(
    runtime_id: str,
    facts: RunFactSlice,
    changes: RunFactChanges,
    receipt: RunMutationResult,
    occurred_at: str,
    receivers: tuple[str, ...],
    *,
    registration: RunRegistration | None = None,
) -> tuple[OriginalRecord, ...]:
    """Fix original computations, source values and complete reports before storage submission."""
    run_id = facts.header.run_id
    # Storage starts at revision zero; original-version identifiers are positive.
    version = receipt.after_revision + 1
    originals = [
        OriginalRecord(OriginalRef(f"operation:{record.ref.operation_id}", version, run_id), record)
        for record in changes.operations
    ]
    originals.extend(
        OriginalRecord(OriginalRef(f"group:{group.group_id}", version, run_id), group)
        for group in changes.groups
    )
    proposal_originals, proposal_reports = _proposal_originals(facts, changes, receipt)
    originals.extend(proposal_originals)
    reports = list(proposal_reports)
    # An Action references its original Decision. Commit both atomically and
    # preserve that dependency in the receiver's indexed delivery order.
    reports.extend(action_records(facts, changes))
    reports.extend(_wait_records(facts, changes, receipt, occurred_at))
    originals.extend(_header_originals(facts, changes, version, receipt))
    reports.extend(
        _lifecycle_reports(runtime_id, facts, changes, version, occurred_at, registration)
    )
    if receipt.before.status == "created" and receipt.after.status == "running":
        header = changes.header or facts.header
        if header.extension_snapshot_id is not None:
            reports.append(
                run_started_record(
                    run_id=run_id,
                    source_sequence=version,
                    created_at=occurred_at,
                    metadata={
                        "output": {},
                        "evaluation_input": header.evaluation_input,
                        "terminal_world": header.terminal_world,
                    },
                )
            )
    originals.extend(
        OriginalRecord(OriginalRef(record.record_id, 1, run_id), record, receivers)
        for record in reports
    )
    return tuple(originals)


def _proposal_originals(
    facts: RunFactSlice, changes: RunFactChanges, receipt: RunMutationResult
) -> tuple[tuple[OriginalRecord, ...], tuple[ExecutionRecord, ...]]:
    run_id = facts.header.run_id
    version = receipt.after_revision + 1
    originals = []
    reports: list[ExecutionRecord] = []
    waiting = facts.header.waiting
    wait_ref = waiting.wait_ref if waiting is not None and waiting.ended_at is None else None
    new_wait_refs = {interval.wait_ref for interval in changes.wait_intervals}
    for record in changes.proposals:
        originals.append(
            OriginalRecord(OriginalRef(f"proposal:{record.iteration_id}", version, run_id), record)
        )
        previous = facts.proposals[record.iteration_id]
        if record.actual_input is not None and (previous is None or previous.actual_input is None):
            assert receipt.commit_id is not None
            originals.append(
                OriginalRecord(
                    OriginalRef(f"planner-input:{record.iteration_id}", 1, run_id),
                    ComputationInput(
                        "planner",
                        record.iteration_id,
                        record.input_revision,
                        record.actual_input,
                        commit_id=receipt.commit_id,
                        committed_revision=receipt.after_revision,
                    ),
                )
            )
        if record.status != "planning" and record.actual_input is not None:
            reports.append(decision_record(run_id, record))
        if (
            record.status in {"accepted", "waited"}
            and record.decisions
            and (previous is None or previous.status == "planning")
        ):
            if record.decisions[0].kind != "wait":
                wait_ref = None
            elif record.action_ids[0] in new_wait_refs:
                wait_ref = record.action_ids[0]
        if (
            record.decisions
            and record.decisions[0].kind in {"wait", "signal"}
            and previous != record
        ):
            reports.append(
                _communication_record(
                    run_id,
                    record,
                    wait_ref=(
                        wait_ref
                        if record.decisions[0].kind == "wait"
                        and record.status in {"accepted", "waited"}
                        else None
                    ),
                )
            )
    return tuple(originals), tuple(reports)


def _wait_records(
    facts: RunFactSlice, changes: RunFactChanges, receipt: RunMutationResult, occurred_at: str
) -> tuple[RunWaitRecord, ...]:
    if not changes.wait_intervals:
        return ()
    header = changes.header or facts.header
    waiting = header.waiting
    return (
        RunWaitRecord(
            record_id=f"{header.run_id}:waiting:{receipt.after_revision}",
            run_id=header.run_id,
            source_sequence=receipt.after_revision + 1,
            created_at=occurred_at,
            source_revision=receipt.after_revision,
            intervals=changes.wait_intervals,
            active_wait_ref=(
                waiting.wait_ref if waiting is not None and waiting.ended_at is None else None
            ),
        ),
    )


def _lifecycle_reports(
    runtime_id: str,
    facts: RunFactSlice,
    changes: RunFactChanges,
    version: int,
    occurred_at: str,
    registration: RunRegistration | None,
) -> tuple[LifecycleRecord, ...]:
    """Derive lifecycle originals from this exact candidate, without reading later live state."""
    header = changes.header or facts.header
    run_id = header.run_id
    reports = []
    identity = {}
    cleanup = header.metadata.get("cleanup")
    previous_cleanup = facts.header.metadata.get("cleanup")
    if cleanup != previous_cleanup and completed_cleanup(previous_cleanup):
        raise ValueError("Cannot change the original completed cleanup proof.")
    cleanup_changed = cleanup is not None and cleanup != previous_cleanup
    if header.extension_snapshot_id is None and (changes.result_changed or cleanup_changed):
        if registration is None or registration.header.run_id != run_id:
            raise ValueError("Unaccepted Run reports require the original registration.")
        identity = {
            "execution_accepted": False,
            "external_run_id": registration.spec.external_run_id if registration.spec else None,
            "parent_run_id": registration.header.parent_run_id,
            "trigger_action_id": registration.header.trigger_action_id,
        }
    if (
        changes.result_changed
        and changes.result is not None
        and (
            header.status in {"succeeded", "failed", "cancelled"}
            and facts.header.status != header.status
        )
    ):
        phase = "rejected" if identity else "terminal"
        rejection = {}
        if identity:
            rejection["error"] = to_json_dict(
                changes.result.error
                or StructuredError(
                    "runtime.run.not_accepted",
                    "Run ended before execution activation was accepted.",
                    source="runtime",
                    details={"status": header.status},
                )
            )
        reports.append(
            LifecycleRecord(
                f"{run_id}:{phase}:{version}",
                runtime_id,
                run_id,
                phase,
                version,
                occurred_at,
                {
                    **identity,
                    **rejection,
                    "status": header.status,
                    "result": to_json_dict(changes.result),
                    "evaluation_input": header.evaluation_input,
                    "terminal_world": header.terminal_world,
                    "execution_facts": {
                        "children_closed": False,
                    },
                },
            )
        )
    if cleanup_changed:
        if not isinstance(cleanup, Mapping):
            raise TypeError("Run cleanup evidence must be an immutable mapping.")
        if completed_cleanup(cleanup):
            reports.append(
                LifecycleRecord(
                    f"{run_id}:cleanup:{version}",
                    runtime_id,
                    run_id,
                    "cleanup",
                    version,
                    occurred_at,
                    {**cleanup, **identity},
                )
            )
    return tuple(reports)


def _header_originals(
    facts: RunFactSlice, changes: RunFactChanges, version: int, receipt: RunMutationResult
) -> tuple[OriginalRecord, ...]:
    run_id = facts.header.run_id
    originals = []
    header = changes.header
    if header is not None:
        actual = header.evaluation_input
        previous = facts.header.evaluation_input
        if actual is not None and actual != previous:
            assert receipt.commit_id is not None
            call_id = actual.get("finish_group_id")
            if not isinstance(call_id, str) or not call_id:
                raise ValueError("Original evaluation input requires finish_group_id.")
            originals.append(
                OriginalRecord(
                    OriginalRef(f"evaluator-input:{call_id}", 1, run_id),
                    ComputationInput(
                        "evaluator",
                        call_id,
                        facts.revision,
                        actual,
                        commit_id=receipt.commit_id,
                        committed_revision=receipt.after_revision,
                    ),
                )
            )
        assessment = header.latest_assessment
        if assessment is not None and assessment != facts.header.latest_assessment:
            originals.append(
                OriginalRecord(
                    OriginalRef(f"assessment:{assessment.evaluation_id}", version, run_id),
                    assessment,
                )
            )
    if changes.result_changed and changes.result is not None:
        originals.append(OriginalRecord(OriginalRef("result", version, run_id), changes.result))
    return tuple(originals)


def _communication_record(
    run_id: str, record: ProposalRecord, *, wait_ref: str | None = None
) -> ActionRecord:
    if (
        record.accepted_at is None
        or len(record.decisions) != 1
        or record.decisions[0].kind not in {"wait", "signal"}
    ):
        raise ValueError("Wait reporting requires the original accepted wait Decision.")
    decision = record.decisions[0]
    result: dict[str, object] = {}
    if decision.kind == "signal":
        result.update(
            accepted_message_id=decision.require_payload(SignalPayload).message_id,
            accepted_action_id=record.signal_receipt_action_id,
        )
    elif record.wake_token is not None and record.wake_due_at is not None:
        result.update(wake_token=record.wake_token, wake_due_at=record.wake_due_at)
    return ActionRecord(
        record_id=f"{record.action_ids[0]}:{record.status}",
        run_id=run_id,
        action_id=record.action_ids[0],
        execution_kind=decision.kind,
        action_type=decision.kind,
        decision_id=record.iteration_id,
        device_id=None,
        parameters={
            key: value for key, value in decision.payload_mapping().items() if key != "payload"
        },
        result=result,
        status="completed",
        created_at=record.accepted_at,
        updated_at=record.accepted_at,
        finished_at=record.accepted_at,
        source_sequence=1,
        metadata={"reason": decision.reason},
        wait_ref=wait_ref,
    )
