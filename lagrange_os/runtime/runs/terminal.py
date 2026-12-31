"""Locally qualified terminal decisions committed with their immutable report originals."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.serialization import deep_copy_contract_value
from lagrange_os.common.time import now_iso
from lagrange_os.harness.evaluation.contracts import RunAssessment
from lagrange_os.harness.session.facts import (
    InvalidateAssessment,
    RetireUnissuedDecisions,
    RunChange,
    RunChanges,
    RunFactSlice,
    RunReadSet,
    SetRunOutcome,
)
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunResult
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.session.state_port import RunEvidencePending
from lagrange_os.runtime.control import ControlDecisionUnavailable, DeadlineExpiry
from lagrange_os.runtime.runs.state.reads import completed_cleanup
from lagrange_os.runtime.runs.terminal_settlement import (
    check_finish_evidence,
    terminal_world_snapshot,
)
from lagrange_os.runtime.storage import StorageError

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime

_LOGGER = get_structured_logger(__name__)


@dataclass(frozen=True)
class TerminalRequest:
    """One original ending input while qualification or its exact commit remains pending."""

    result: RunResult
    reason: str
    assessment: RunAssessment | None = None
    group_id: str | None = None


def retain_terminal_request(
    runtime: AgentRuntime,
    run_id: str,
    *,
    candidate: RunResult,
    reason: str | None,
    finish_state: RunState | None = None,
    expected_generation: int | None = None,
    source_revision: int | None = None,
    deadline: DeadlineExpiry | None = None,
) -> TerminalRequest | None:
    """Fix an original candidate and order control intake without provider or storage I/O."""
    if candidate.run_id != run_id or candidate.status not in TERMINAL_RUN_STATUSES:
        raise ValueError("Terminal candidate must name this Run and a terminal status.")
    result = deep_copy_contract_value(candidate)
    if result.completed_at is None:
        result = replace(result, completed_at=now_iso())
    group = finish_state.latest_decision_group if finish_state is not None else None
    original = TerminalRequest(
        result,
        reason or result.status,
        finish_state.latest_assessment if finish_state is not None else None,
        group.group_id if group is not None else None,
    )
    status = result.status
    assert status == "succeeded" or status == "failed" or status == "cancelled"
    if deadline is not None:
        if status != "failed":
            raise ValueError("Deadline expiry must retain a failed terminal candidate.")
        retained = runtime._control.retain_deadline_end_request(
            run_id, original=original, reason=original.reason, deadline=deadline
        )
    else:
        retained = runtime._control.retain_end_request(
            run_id,
            status=status,
            original=original,
            reason=original.reason,
            expected_generation=expected_generation,
            source_revision=source_revision,
        )
    if retained is not None and not isinstance(retained, TerminalRequest):
        raise TypeError("Control retained an invalid terminal input.")
    return retained


def advance_terminal(runtime: AgentRuntime, run_id: str) -> bool:
    """Attempt the current original once; unknown keeps its decision and never reruns effects."""
    from lagrange_os.runtime.runs.cleanup import resume_run_cleanup

    with runtime._state_port.progression_read_scope(run_id):
        return _advance_terminal_scoped(runtime, run_id, resume_run_cleanup)


def _advance_terminal_scoped(
    runtime: AgentRuntime, run_id: str, resume_run_cleanup: Callable[[AgentRuntime, str], None]
) -> bool:
    original = runtime._control.end_request(run_id)
    local = runtime._control.snapshot(run_id, on_input_settled=partial(resume_run_cleanup, runtime))
    if local.terminal is not None and not local.terminal_committed:
        # The terminal header can be visible before the original receipt is known.
        if not runtime._state_port.resolve_pending_terminal(local.terminal):
            return False
        if not runtime._control.snapshot(run_id).terminal_committed:
            # A sealed rollback lets the next pass qualify the original against fresh facts.
            return True
        assert isinstance(original, TerminalRequest)
        return _finish_confirmed_terminal(runtime, run_id, original, local.terminal.terminal_status)
    if local.unflushed_local_guards:
        return False
    facts = runtime._state_port.read_facts(run_id, RunReadSet(include_latest_group=True))
    if facts.header.status in TERMINAL_RUN_STATUSES:
        claimed = original is not None and runtime._control.retire_end_request(run_id, original)
        _finish_terminal_diagnostics(
            runtime,
            run_id,
            facts.header.status,
            original.reason if claimed and isinstance(original, TerminalRequest) else None,
        )
        return True
    if not isinstance(original, TerminalRequest) or local.terminal is not None:
        return False
    result = original.result
    assessment = original.assessment if result.status == "succeeded" else None
    checked = (
        check_finish_evidence(runtime, run_id, assessment, facts)
        if result.status == "succeeded"
        else None
    )
    if checked == "pending":
        return False
    if isinstance(checked, StructuredError):
        _retire_invalid_finish(runtime, run_id, original, facts.revision, checked)
        return False
    if result.terminal_world is None:
        result = replace(result, terminal_world=terminal_world_snapshot(assessment, checked))
    changes = _terminal_changes(original, result, facts)
    return _commit_terminal(runtime, run_id, original, changes, facts.revision)


def _terminal_changes(
    original: TerminalRequest, result: RunResult, facts: RunFactSlice
) -> RunChanges:
    changes: list[RunChange] = []
    group = facts.groups.get(facts.latest_group_id) if facts.latest_group_id is not None else None
    if group is not None:
        changes.append(
            RetireUnissuedDecisions(
                (group.group_id,),
                original.result.error
                or StructuredError(
                    "runtime.action.not_dispatched",
                    "Run ended before the Action entered dispatch.",
                    source="runtime",
                ),
            )
        )
    confirmed = None
    if (
        group is not None
        and original.group_id == group.group_id
        and group.governance_approved
        and 0 in group.dispatch_started
        and group.decisions[0].kind == "finish"
        and group.finish_result() is not None
        and result.status == group.decisions[0].payload_mapping().get("status")
    ):
        confirmed = group.iteration_id
    changes.append(
        SetRunOutcome(
            result.status, result, last_error=result.error, confirmed_finish_iteration_id=confirmed
        )
    )
    return RunChanges(tuple(changes), original.result.completed_at or now_iso())


def _commit_terminal(
    runtime: AgentRuntime,
    run_id: str,
    original: TerminalRequest,
    changes: RunChanges,
    revision: int,
) -> bool:
    try:
        receipt = runtime._state_port.apply(
            run_id,
            changes,
            expected_revision=revision,
        )
    except ControlDecisionUnavailable:
        return False
    except (StorageError, TimeoutError) as error:
        if isinstance(error, StorageError) and error.code != "resolve_commit_timeout":
            raise
        ticket = runtime._control.snapshot(run_id).terminal
        if ticket is None or runtime._control.abandoned.pending_terminal_write(ticket) is None:
            raise
        from lagrange_os.runtime.runs.cleanup import cleanup_budget

        # Success candidates have no cleanup budget until their write becomes uncertain.
        cleanup_budget(runtime, run_id)
        runtime._run_message_pump.notify()
        return False
    return _finish_confirmed_terminal(runtime, run_id, original, receipt.after.status)


def _finish_confirmed_terminal(
    runtime: AgentRuntime, run_id: str, original: TerminalRequest, status: str
) -> bool:
    claimed = runtime._control.retire_end_request(run_id, original)
    _finish_terminal_diagnostics(runtime, run_id, status, original.reason if claimed else None)
    runtime._execution_report_delivery.notify(run_id)
    return True


def _finish_terminal_diagnostics(
    runtime: AgentRuntime, run_id: str, status: str, reason: str | None
) -> None:
    """Emit the original terminal event, then finish its root outside Control locks."""
    if runtime._hooks is not None:
        local = runtime._control.find_snapshot(run_id)
        if local is not None:
            runtime._hooks.terminal(run_id, local.root_run_id)
    try:
        if reason is not None:
            runtime._diagnostics.emit(run_id, f"run_{status}", {"reason": reason})
    except Exception as failure:  # noqa: BLE001 - committed facts remain authoritative.
        try:
            _LOGGER.warning(
                "runtime.run.terminal_output_failed",
                extra=structured_log_extra(
                    run_id=run_id, stage="terminal_event", exception_type=type(failure).__name__
                ),
            )
        except Exception:  # noqa: BLE001 - diagnostic logging cannot block cleanup.
            pass
    finally:
        runtime._diagnostics.finish(run_id)


def _retire_invalid_finish(
    runtime: AgentRuntime,
    run_id: str,
    original: TerminalRequest,
    revision: int,
    error: StructuredError,
) -> None:
    changes: list[RunChange] = []
    if original.assessment is not None:
        changes.append(InvalidateAssessment(original.assessment.evaluation_id, error))
    if original.group_id is not None:
        changes.append(RetireUnissuedDecisions((original.group_id,), error))
    if changes:
        runtime._state_port.apply(
            run_id, RunChanges(tuple(changes), now_iso()), expected_revision=revision
        )
    if runtime._control.retire_end_request(run_id, original):
        from lagrange_os.runtime.runs.control_input import sync_control_input

        sync_control_input(runtime, run_id)


def run_cleanup_complete(
    runtime: AgentRuntime, run_id: str, *, facts: RunFactSlice | None = None
) -> bool:
    """Read confirmed cleanup separately from business terminal status."""
    metadata = (
        facts.header.metadata if facts is not None else runtime._state_port.read_metadata(run_id)
    )
    return completed_cleanup(metadata.get("cleanup"))


def pending_child_ids(runtime: AgentRuntime, run_id: str) -> set[str]:
    """Return each outstanding child once, including an admitted, unclaimed spawn."""
    from lagrange_os.runtime.runs.spawn import pending_spawns

    pending = {entry.message.target_run_id for entry in pending_spawns(runtime._state_port, run_id)}
    return pending | {
        child
        for child in runtime._control.child_run_ids(run_id)
        if not run_cleanup_complete(runtime, child)
    }


def run_execution_facts(
    runtime: AgentRuntime,
    run_id: str,
    *,
    on_input_settled: Callable[[str], None] | None = None,
) -> dict[str, bool]:
    """Report the direct child owners that still have work in this tree."""
    runtime._control.snapshot(run_id, on_input_settled=on_input_settled)
    return {"children_closed": not pending_child_ids(runtime, run_id)}


def terminal_committed(runtime: AgentRuntime, run_id: str) -> bool:
    """Read confirmed business status without conflating it with cleanup completion."""
    try:
        return runtime._state_port.read_control(run_id).status in TERMINAL_RUN_STATUSES
    except RunEvidencePending:
        return False
