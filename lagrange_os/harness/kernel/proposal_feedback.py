"""Deliver committed dispositions at a safe boundary, including the last loop call."""

from collections.abc import Callable
from dataclasses import replace

from lagrange_os.common.bounded_call import bounded_call
from lagrange_os.common.time import now_iso
from lagrange_os.harness.kernel.components import HarnessComponents
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.session.facts import ConfirmLoopFeedback, RunChanges
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES
from lagrange_os.harness.session.state_port import RunControlSnapshot, RunStatePort


def _current_feedback(
    port: RunStatePort, run_id: str, iteration_hint: str | None
) -> tuple[RunControlSnapshot, ProposalRecord | None]:
    if iteration_hint is None:
        control = port.read_control(run_id)
    else:
        control, record = port.read_proposal_with_control(run_id, iteration_hint)
        if iteration_hint == f"iteration_{control.iteration_index}":
            return control, record
    return port.read_proposal_with_control(
        run_id, f"iteration_{control.iteration_index}", expected_revision=control.state_revision
    )


def deliver_loop_feedback(
    components: HarnessComponents,
    run_id: str,
    *,
    settled: bool = False,
    iteration_hint: str | None = None,
    confirm: Callable[[RunChanges], None] | None = None,
    defer_confirm: list[ConfirmLoopFeedback] | None = None,
) -> None:
    """An idempotent loop may receive the same original again if its receipt was lost."""
    callback = getattr(components.agent_loop, "on_proposal_feedback", None)
    if callback is None:
        return
    control, record = _current_feedback(components.state_port, run_id, iteration_hint)
    effective_confirmed = control.loop_feedback_revision
    if defer_confirm:
        effective_confirmed = max(effective_confirmed, *(item.revision for item in defer_confirm))
    if (
        record is None
        or record.status == "planning"
        or record.call_was_skipped
        or (not settled and record.error is not None and record.error.code == "agent_loop.timeout")
        or record.disposition_revision <= effective_confirmed
    ):
        return
    if record.status == "accepted" and record.decisions and record.decisions[0].kind == "finish":
        if control.status not in TERMINAL_RUN_STATUSES:
            return
        record = (
            replace(record, finish_confirmed=True)
            if control.confirmed_finish_iteration_id == record.iteration_id
            else replace(record, status="discarded", reason_code="control_invalidated")
        )

    def deliver() -> None:
        with components.resource_scope() as permitted:
            if not permitted:
                raise RuntimeError("Loop feedback scope is sealed.")
            callback(record)

    intent = ConfirmLoopFeedback(record.disposition_revision)
    if confirm is not None:
        # Terminal feedback already runs on the detachable release executor. Its
        # actual resource use spans the callback, even after the grace expires.
        deliver()
        confirm(RunChanges((intent,), now_iso()))
        return
    bounded_call(deliver, control.controls.call_timeout_s, name="lagrange-loop-feedback")
    if defer_confirm is not None:
        defer_confirm.append(intent)
        return
    components.state_port.apply(run_id, RunChanges((intent,), now_iso()))


def flush_deferred_feedback(
    components: HarnessComponents,
    run_id: str,
    pending_feedback: list[ConfirmLoopFeedback],
) -> None:
    """Commit any deferred ConfirmLoopFeedback intents before yielding out of the kernel turn."""
    if not pending_feedback:
        return
    highest = max(item.revision for item in pending_feedback)
    pending_feedback.clear()
    try:
        components.state_port.apply(run_id, RunChanges((ConfirmLoopFeedback(highest),), now_iso()))
    except Exception:
        # Idempotent feedback listeners can safely receive a disposition again after receipt loss.
        return
