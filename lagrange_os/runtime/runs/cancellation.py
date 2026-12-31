"""Immediate local cancellation and evidence-qualified recovery continuation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.time import now_iso
from lagrange_os.harness.session.facts import RunChanges, SetMetadata, SetPlanning
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunResult
from lagrange_os.runtime.contracts.run_control import RunCancelReceipt
from lagrange_os.runtime.operations.cancellation import request_stop
from lagrange_os.runtime.runs.cleanup import request_run_cleanup, start_run_cleanup
from lagrange_os.runtime.runs.terminal import TerminalRequest

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def request_local_cancellation(runtime: AgentRuntime, run_id: str, reason: str | None) -> None:
    """Request local cleanup without reconstructing an already detached Run."""
    if runtime._control.find_snapshot(run_id) is None:
        return
    try:
        request_run_cleanup(
            runtime,
            run_id,
            candidate=RunResult(
                run_id,
                "cancelled",
                output={"reason": reason} if reason else {},
                completed_at=now_iso(),
            ),
            reason=reason,
        )
    except KeyError as error:
        if error.args != (run_id,) or runtime._control.find_snapshot(run_id) is not None:
            raise


def cancel_run(runtime: AgentRuntime, run_id: str, reason: str | None) -> RunCancelReceipt:
    """Accept cutoff before any storage or provider wait and expose the actual decision state."""
    request_local_cancellation(runtime, run_id, reason)
    local = runtime._control.find_snapshot(run_id)
    if local is None:
        return _historical_cancel_receipt(runtime, run_id)
    return RunCancelReceipt(
        run_id=run_id,
        control_accepted=True,
        ending_decision_pending=(local.terminal is not None and not local.terminal_committed)
        or local.ending_requested,
        committed_terminal_status=local.terminal.terminal_status
        if local.terminal is not None and local.terminal_committed
        else None,
        cleanup_complete=local.cleanup_settled,
    )


def _historical_cancel_receipt(runtime: AgentRuntime, run_id: str) -> RunCancelReceipt:
    historical = runtime._state_port.read_control(run_id)
    assert (
        historical.status == "succeeded"
        or historical.status == "failed"
        or historical.status == "cancelled"
    )
    return RunCancelReceipt(
        run_id,
        control_accepted=True,
        ending_decision_pending=False,
        committed_terminal_status=historical.status,
        cleanup_complete=True,
    )


def handle_run_authority_invalidated(
    runtime: AgentRuntime,
    *,
    run_id: str,
    owning_root_run_id: str,
    error: StructuredError,
) -> None:
    """A rejected external authority immediately seals the appropriate original scope."""
    target = owning_root_run_id if error.code == "execution.fenced" else run_id
    invalidate_run_subtree_locally(runtime, target, error.message)


def is_run_authority_valid(runtime: AgentRuntime, run_id: str) -> bool:
    """Read the sole local authority projection without acquiring domain locks."""
    return runtime._control.execution_permitted(run_id)


def invalidate_run_subtree_locally(runtime: AgentRuntime, run_id: str, reason: str | None) -> None:
    """Retain original settlement responsibility even if business terminal was already decided."""
    cancel_run(runtime, run_id, reason)


def cancel_active_descendants(runtime: AgentRuntime, run_id: str, reason: str) -> None:
    """Seal all existing descendants locally, including starts not yet committed to storage."""
    for child_id in runtime._control.child_run_ids(run_id):
        cancel_run(runtime, child_id, reason)


def terminalize_recovery_branch(
    runtime: AgentRuntime,
    run_id: str,
    *,
    generation: int,
    source_revision: int,
    error: StructuredError,
) -> bool:
    """Accept the branch ending against the same local generation and committed evidence."""
    local = runtime._control.snapshot(run_id)
    if local.terminal is not None:
        return False
    original = TerminalRequest(
        RunResult(run_id, "cancelled", error=error, completed_at=now_iso()),
        error.message,
    )
    from lagrange_os.runtime.recovery.fences import prepare_physical_guard

    guard = prepare_physical_guard(runtime, ((run_id, source_revision),))
    retained = guard(
        lambda: (
            runtime._control.retain_end_request(
                run_id,
                status="cancelled",
                original=original,
                reason=error.message,
                expected_generation=generation,
                source_revision=source_revision,
            )
            is not None
        )
    )
    if not retained:
        return False
    request_stop(runtime, run_id, reason=error.message)
    start_run_cleanup(runtime, run_id)
    return False  # This pass accepted control; canonical terminal publication occurs in cleanup.


def resume_recovered_root(
    runtime: AgentRuntime,
    root_id: str,
    *,
    generation: int,
    source_revisions: tuple[tuple[str, int], ...],
    retired_revisions: tuple[tuple[str, int], ...] = (),
    runtime_revision: int | None = None,
) -> bool:
    """Commit the new planning input while containment is closed, then release that exact vector."""
    from lagrange_os.runtime.recovery.context_input import (
        RECOVERY_INPUT_DIGEST,
        shared_recovery_input_digest,
    )

    local = runtime._control.snapshot(root_id)
    if not local.recovery_blocked or local.generation != generation:
        return False
    facts = runtime._state_port.read_facts(root_id)
    if (
        facts.header.status in TERMINAL_RUN_STATUSES
        or dict(source_revisions).get(root_id) != facts.revision
    ):
        return False
    revisions = dict(source_revisions)
    for run_id, revision in source_revisions:
        member = runtime._control.find_snapshot(run_id)
        if (
            member is None
            or member.root_run_id != root_id
            or member.closing
            or member.terminal is not None
        ):
            continue
        source = (
            facts
            if run_id == root_id
            else runtime._state_port.read_facts(run_id, expected_revision=revision)
        )
        if source.header.status in TERMINAL_RUN_STATUSES:
            continue
        digest = shared_recovery_input_digest(runtime, source)
        if (
            source.header.metadata.get("recovery_resume_generation") == generation
            and source.header.metadata.get(RECOVERY_INPUT_DIGEST) == digest
        ):
            continue
        receipt = runtime._state_port.apply(
            run_id,
            RunChanges(
                (
                    SetPlanning(
                        input_revision=source.header.planning_input_revision + 1,
                        non_result_revision=source.header.planning_input_revision + 1,
                    ),
                    SetMetadata(
                        {
                            **source.header.metadata,
                            "recovery_resume_generation": generation,
                            RECOVERY_INPUT_DIGEST: digest,
                        }
                    ),
                ),
                now_iso(),
            ),
            expected_revision=source.revision,
        )
        revisions[run_id] = receipt.after.state_revision
    from lagrange_os.runtime.recovery.fences import prepare_physical_guard

    vector = tuple(sorted(revisions.items()))
    guard = prepare_physical_guard(
        runtime, vector, runtime_revision, retired_revisions=retired_revisions
    )
    if not guard(
        lambda: runtime._control.release_scope(
            root_id, generation=generation, source_revisions=vector
        )
    ):
        return False
    _wake_recovered_root(runtime, root_id)
    return True


def _wake_recovered_root(runtime: AgentRuntime, root_id: str) -> None:
    from lagrange_os.runtime.runs.control_input import sync_control_input, wake_surviving_runs
    from lagrange_os.runtime.runs.retirement import retire_settled_tree_subtrees

    sync_control_input(runtime, root_id)
    wake_surviving_runs(runtime, root_id)
    retire_settled_tree_subtrees(runtime, root_id)
