"""Finite business workers using RuntimeControl's sole progression ownership."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, InvalidStateError
from functools import partial
from threading import Event, Lock
from typing import TYPE_CHECKING, cast

from runtime_trace import wrap

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.time import now_iso
from lagrange_os.harness.hooks.contracts import HookYield
from lagrange_os.harness.kernel import HarnessKernel
from lagrange_os.harness.kernel.decision_group_runner import unissued_decision_indexes
from lagrange_os.harness.kernel.types import KernelResult, KernelRun
from lagrange_os.harness.session.facts import RunChanges, RunFactSlice, RunReadSet, SetRunOutcome
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunHandle, RunResult
from lagrange_os.harness.session.state_port import (
    RunEvidencePending,
    RunRevisionConflict,
)
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control import (
    ControlSnapshot,
    NotificationTicket,
    ProgressionTicket,
    RuntimeControl,
)
from lagrange_os.runtime.control.daemon_executor import DaemonExecutor
from lagrange_os.runtime.runs.spawn import pending_spawns

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def drive_run_until_yield(runtime: AgentRuntime, run_id: str) -> RunHandle:
    """Drive confirmed facts once; unknown storage never becomes a provider failure."""
    try:
        with runtime._diagnostics.stage(run_id, "run.progress"):
            _drive_run(runtime, run_id)
    except HookYield:
        pass  # The original checkpoint release or a new factual input owns the next wake.
    except (RunEvidencePending, RunRevisionConflict):
        from lagrange_os.runtime.operations.status_updates import settle_actual_invocations

        # Retain the current input before resolving its dependency. A still-pending
        # original commit blocks dispatch until its own receipt funds the handoff.
        runtime._dispatcher.submit_after_inflight(run_id)
        try:
            settle_actual_invocations(runtime, run_id)
        except (RunEvidencePending, RunRevisionConflict):
            pass  # Original evidence and the retained progression keep their owners.
    except Exception as error:
        from lagrange_os.runtime.runs.cleanup import request_run_cleanup

        request_run_cleanup(
            runtime,
            run_id,
            candidate=RunResult(
                run_id,
                "failed",
                completed_at=now_iso(),
                error=StructuredError(
                    "runtime.run.progression_failed",
                    "Run progression could not complete.",
                    source="runtime",
                    details={"exception_type": type(error).__name__},
                ),
            ),
            reason="Run progression failed",
        )
    return runtime._require_run(run_id)


def _progression_ready(
    runtime: AgentRuntime, owner: ControlSnapshot, revision: int | None = None
) -> bool:
    """Keep the original owner and hand newer or unconfirmed input to its followup."""
    current = owner if revision is None else runtime._control.snapshot(owner.run_id)
    if not runtime._control.execution_permitted(current.run_id):
        return False
    if current.generation != owner.generation:
        # A sibling's cleanup can advance the shared generation after this
        # live Run has already consumed its checkpoint wake.
        if not current.ending_requested:
            runtime._dispatcher.schedule(current.run_id)
        return False
    if (
        revision is not None
        and runtime._state_port.read_control(owner.run_id).state_revision != revision
    ):
        runtime._dispatcher.submit_after_inflight(current.run_id)
        return False
    return True


def _drive_run(runtime: AgentRuntime, run_id: str) -> None:
    from lagrange_os.runtime.runs.wake import consume_due_wake, project_wake, start_deadline

    with runtime._state_port.progression_read_scope(run_id):
        local = runtime._control.snapshot(run_id)
        if not _progression_ready(runtime, local):
            return
        facts = runtime._state_port.read_facts(run_id)
        if facts.header.status in TERMINAL_RUN_STATUSES or not _progression_ready(
            runtime, local, facts.revision
        ):
            return
        before = start_deadline(runtime, facts, generation=local.generation)
        if not _progression_ready(runtime, local, before.state_revision):
            return
        before = consume_due_wake(runtime, before)
        project_wake(runtime, before, generation=local.generation)
        waiting_for_children = before.state_revision == facts.revision and _awaiting_child_results(
            runtime, facts
        )
        if runtime._hooks is not None:
            runtime._hooks.parent_wait(run_id, waiting_for_children, revision=before.state_revision)
        if waiting_for_children or (
            before.state_revision == facts.revision and _settled_waiting_yield(runtime, facts)
        ):
            return
        if not _progression_ready(runtime, local, before.state_revision):
            return
        _, capture = runtime._state_port.apply_progression(
            before,
            RunChanges((SetRunOutcome("running"),), now_iso()),
            capture=True,
        )
        assert capture is not None
        with runtime._diagnostics.stage(run_id, "run.state.snapshot_copy"):
            snapshot = capture.materialize()
        spec = runtime._state_port.read_run_spec(run_id)
        if not _progression_ready(runtime, local, snapshot.state_revision):
            return
        run = KernelRun(
            spec=spec,
            state=snapshot.state,
            state_revision=snapshot.state_revision,
            control_identity=(local.root_run_id, local.generation),
        )
        result = HarnessKernel().run_until_blocked_or_terminal(run, runtime._components[run_id])
        apply_kernel_result(runtime, result)
        if result.state.status in TERMINAL_RUN_STATUSES:
            return  # The original ending owner now retains qualification and commit work.
        if runtime._hooks is not None and runtime._control.child_run_ids(run_id):
            latest = runtime._state_port.read_facts(run_id)
            runtime._hooks.parent_wait(
                run_id, _awaiting_child_results(runtime, latest), revision=latest.revision
            )
        committed = runtime._state_port.read_control(run_id)
        if (
            committed.status not in TERMINAL_RUN_STATUSES
            and committed.planning_eligibility
            in {"plan", "resume_approval", "exhausted", "no_progress"}
            and result.result.output.get("reason") != "execution_report_backpressure"
        ):
            runtime._dispatcher.submit_after_inflight(run_id)


def _settled_waiting_yield(runtime: AgentRuntime, facts: RunFactSlice) -> bool:
    """Skip a no-op waiting->running->waiting flip when no work can enter the kernel."""
    control = facts.control
    if (
        control.status != "waiting"
        or control.planning_eligibility != "waiting"
        or control.has_escalations
        or control.has_recovery
        or facts.result is None
        or facts.result.status != "waiting"
        or facts.result.output.get("stage") != "evaluation"
        or facts.result.output.get("reason") != "awaiting_input"
    ):
        return False
    run_id = facts.header.run_id
    components = runtime._components.get(run_id)
    if components is None or not components.can_dispatch(run_id):
        return False
    iteration_id = f"iteration_{control.iteration_index}" if control.iteration_index > 0 else None
    proposal_ids = (iteration_id,) if iteration_id is not None else ()
    latest = runtime._state_port.read_facts(
        run_id,
        RunReadSet(proposal_ids=proposal_ids, include_latest_group=True),
        expected_revision=facts.revision,
    )
    if iteration_id is not None:
        proposal = latest.proposals[iteration_id]
        if proposal is not None and (
            (
                proposal.status == "planning"
                and (proposal.candidate_output is not None or proposal.error is not None)
            )
            or (
                proposal.disposition_revision > control.loop_feedback_revision
                and getattr(components.agent_loop, "on_proposal_feedback", None) is not None
            )
        ):
            return False
    group = latest.groups[latest.latest_group_id] if latest.latest_group_id is not None else None
    if group is not None and (
        (not group.dispatch_closed and unissued_decision_indexes(group))
        or group.finish_result() is not None
    ):
        return False
    return True


def _awaiting_child_results(runtime: AgentRuntime, facts: RunFactSlice) -> bool:
    """Keep a settled parent yield until a child result or independent input funds new work."""
    if (
        facts.control.status != "waiting"
        or facts.control.planning_eligibility != "waiting"
        or facts.control.has_escalations
        or not facts.control.pending_operation_count
        or facts.result is None
        or facts.result.output.get("stage") != "evaluation"
        or facts.result.output.get("reason") not in {"awaiting_input", "group_dispatched"}
    ):
        return False
    run_id = facts.header.run_id
    queued = {item.message.target_run_id for item in pending_spawns(runtime._state_port, run_id)}
    children = queued | set(runtime._state_port.child_run_ids(run_id))
    if not children:
        return False
    # A waiting outcome alone cannot rule out retained proposal output, unfinished
    # dispatch, finish evaluation or a loop feedback receipt on a later revision.
    iteration_id = f"iteration_{facts.control.iteration_index}"
    latest = runtime._state_port.read_facts(
        run_id,
        RunReadSet(proposal_ids=(iteration_id,), include_latest_group=True),
        expected_revision=facts.revision,
    )
    proposal = latest.proposals[iteration_id]
    group = latest.groups[latest.latest_group_id] if latest.latest_group_id is not None else None
    if (
        proposal is None
        or proposal.status not in {"accepted", "waited"}
        or group is None
        or unissued_decision_indexes(group)
        or group.finish_result() is not None
        or (
            proposal.disposition_revision > facts.control.loop_feedback_revision
            and getattr(runtime._components[run_id].agent_loop, "on_proposal_feedback", None)
            is not None
        )
    ):
        return False
    pending = runtime._state_port.read_pending_operations(run_id, expected_revision=facts.revision)
    return bool(pending) and all(
        item.ref.kind == "delegation" and item.ref.operation_id in children for item in pending
    )


def apply_kernel_result(runtime: AgentRuntime, kernel_result: KernelResult) -> RunHandle:
    """Publish a yield against current confirmed facts; terminal ordering stays with its owner."""
    run_id = kernel_result.state.run_id
    local = runtime._control.snapshot(run_id)
    facts = runtime._state_port.read_facts(run_id)
    current = facts.control
    if (
        current.status in TERMINAL_RUN_STATUSES
        or not runtime._control.execution_permitted(run_id)
        or local.closing
        or local.terminal is not None
    ):
        return runtime._require_run(run_id)
    if kernel_result.state.status in TERMINAL_RUN_STATUSES:
        # The fixed terminal candidate has its own retained owner. An unrelated
        # unconfirmed commit delays qualification; it cannot discard this result.
        return runtime._commit_terminal_run(state=kernel_result.state, result=kernel_result.result)
    revision = kernel_result.approval_wait_revision
    if revision is not None:
        # Recovery may have retired the approval while the original worker was yielding.
        group = kernel_result.state.latest_decision_group
        if (
            not current.pending_approval_count
            or group is None
            or group.dispatch_closed
            or (group.root_run_id, group.control_generation)
            != (local.root_run_id, local.generation)
        ):
            return runtime._require_run(run_id)
    if current.status != kernel_result.state.status or facts.result != kernel_result.result:
        runtime._state_port.apply(
            run_id,
            RunChanges(
                (SetRunOutcome(kernel_result.state.status, kernel_result.result),), now_iso()
            ),
            expected_revision=current.state_revision if revision is None else revision,
        )
        if revision is not None:
            runtime._diagnostics.emit(run_id, "run_waiting", {"reason": "escalation_required"})
    if kernel_result.result.output.get("reason") == "execution_report_backpressure":
        runtime._execution_report_delivery.wait_for_capacity(run_id)
    return runtime._require_run(run_id)


class RuntimeRunDispatcher:
    """Own only the finite worker pool; all per-Run ownership resides in Control."""

    def __init__(
        self,
        control: RuntimeControl,
        *,
        max_workers: int,
        advance_run: Callable[[str], RunHandle],
        require_run_handle: Callable[[str], RunHandle],
        on_progression_released: Callable[[str], None],
    ) -> None:
        if type(max_workers) is not int or max_workers <= 0:
            raise RuntimeContractError(
                "runtime.contract.invalid_config", "max_run_workers must be positive."
            )
        self._control = control
        self._advance_run = advance_run
        self._require_run_handle = require_run_handle
        self._on_progression_released = on_progression_released
        self._closed = Event()
        self._jobs_lock = Lock()
        self._jobs: dict[int, Future[RunHandle]] = {}
        self._pool = DaemonExecutor(max_workers=max_workers, thread_name_prefix="lagrange-run")

    @property
    def closed(self) -> bool:
        """Whether this pool still accepts ownership handoffs."""
        return self._closed.is_set()

    def ensure_open(self) -> None:
        """Reject submission once pool shutdown begins."""
        if self.closed:
            raise RuntimeContractError("runtime.closed", "AgentRuntime is closed.")

    def schedule(self, run_id: str) -> ProgressionTicket | None:
        """Hand confirmed input to its progression owner without reading another Run fact."""
        self.ensure_open()
        candidate: Future[RunHandle] = Future()
        ticket, claimed = self._control.request_progression(run_id, handle=candidate)
        if ticket is not None and claimed:
            self._submit_owner(ticket)
        return ticket

    def submit(self, run_id: str, *, wait: bool = False) -> RunHandle:
        """Merge a request atomically and wait on the original owner's Future if requested."""
        ticket = self.schedule(run_id)
        if ticket is not None and wait:
            return cast(Future[RunHandle], ticket.handle).result()
        return self._require_run_handle(run_id)

    def submit_after_inflight(self, run_id: str) -> RunHandle:
        """Request a further stage without introducing another advancement owner."""
        return self.submit(run_id)

    def submit_reserved(self, ticket: ProgressionTicket, *, wait: bool = False) -> RunHandle:
        """Hand an already registered original owner to the pool without another request."""
        completion = cast(Future[RunHandle], ticket.handle)
        self._submit_owner(ticket)
        if wait:
            return completion.result()
        return self._require_run_handle(ticket.run_id)

    def _submit_owner(self, ticket: ProgressionTicket) -> None:
        completion = cast(Future[RunHandle], ticket.handle)
        notifications = self._control.notifications(ticket.run_id)
        try:
            self.ensure_open()
            future = self._pool.submit(wrap(self._run_owner), ticket, notifications)
        except BaseException as error:
            # submit can enqueue before raising. Only Control can distinguish a
            # late unstarted wrapper from the actual worker already using its owner.
            if self._control.revoke_unstarted_progression(ticket):
                self._settle(completion, error=error)
                self._on_progression_released(ticket.run_id)
            raise
        # These calls may invoke arbitrary callbacks synchronously. They are
        # intentionally outside every RuntimeControl critical section.
        with self._jobs_lock:
            self._jobs[ticket.token] = future
        future.add_done_callback(partial(self._pool_done, ticket))

    def _run_owner(
        self, ticket: ProgressionTicket, notifications: tuple[NotificationTicket, ...]
    ) -> RunHandle:
        completion = cast(Future[RunHandle], ticket.handle)
        if completion.done():
            return completion.result()
        if self.closed or not self._control.start_progression(ticket):
            handle = self._require_run_handle(ticket.run_id)
            if self._control.revoke_unstarted_progression(ticket):
                self._settle(
                    cast(Future[RunHandle], ticket.handle),
                    handle=handle,
                )
                try:
                    self._on_progression_released(ticket.run_id)
                finally:
                    self._submit_followup(ticket.run_id)
            return handle
        for notification in notifications:
            self._control.acknowledge_notification(notification)
        try:
            handle = self._advance_run(ticket.run_id)
        except BaseException as error:
            self._finish(ticket, error=error)
            raise
        self._finish(ticket, handle=handle)
        return handle

    def _finish(
        self,
        ticket: ProgressionTicket,
        *,
        handle: RunHandle | None = None,
        error: BaseException | None = None,
    ) -> None:
        try:
            self._settle(cast(Future[RunHandle], ticket.handle), handle=handle, error=error)
        finally:
            followup = self._control.release_progression(ticket)
            try:
                self._on_progression_released(ticket.run_id)
            finally:
                if followup and error is None and not self.closed:
                    self._submit_followup(ticket.run_id)

    def _submit_followup(self, run_id: str) -> None:
        """Reclaim retained input once; cutoff or pending facts keep it in Control."""
        if self.closed:
            return
        completion: Future[RunHandle] = Future()
        try:
            ticket, claimed = self._control.request_progression(run_id, handle=completion)
        except KeyError as error:
            if error.args != (run_id,) or self._control.find_snapshot(run_id) is not None:
                raise
            return  # The released original let the complete tree retire.
        if ticket is not None and claimed:
            try:
                self._submit_owner(ticket)
            except RuntimeContractError as error:
                if error.code != "runtime.closed" or not self.closed:
                    raise
                # _submit_owner retracts the unentered ticket. Concurrent Close
                # owns the retained input; no old worker may bypass its cutoff.
            except RuntimeError:
                if not self.closed:
                    raise
                # Pool.shutdown may win after ensure_open but before submit.
                # The same revoked ticket remains owned by the Close cutoff.

    @staticmethod
    def _settle(
        completion: Future[RunHandle],
        *,
        handle: RunHandle | None = None,
        error: BaseException | None = None,
    ) -> None:
        try:
            if error is not None:
                completion.set_exception(error)
            elif handle is not None:
                completion.set_result(handle)
        except InvalidStateError:
            # A submit failure/late executor callback refers to this original
            # completion only; it must never settle a newer progression owner.
            pass

    def _pool_done(self, ticket: ProgressionTicket, future: Future[RunHandle]) -> None:
        with self._jobs_lock:
            self._jobs.pop(ticket.token, None)
        if self._control.find_snapshot(ticket.run_id) is None:
            return
        error = (
            RuntimeContractError("runtime.closed", "Run was not started.")
            if future.cancelled()
            else future.exception()
        )
        if error is not None and self._control.revoke_unstarted_progression(ticket):
            self._settle(cast(Future[RunHandle], ticket.handle), error=error)
            self._on_progression_released(ticket.run_id)

    def detach(self, ticket: ProgressionTicket, handle: RunHandle) -> None:
        """Release only a terminal Run's original worker and settle its waiting caller."""
        if self._control.abandoned.detach_progression(ticket):
            with self._jobs_lock:
                future = self._jobs.get(ticket.token)
            if future is not None:
                self._pool.detach(cast(Future[object], future))
            self._settle(cast(Future[RunHandle], ticket.handle), handle=handle)

    def force_detach(self, ticket: ProgressionTicket, *, error: BaseException) -> None:
        """Detach an already-cleared progression worker and settle its waiting caller."""
        with self._jobs_lock:
            future = self._jobs.pop(ticket.token, None)
        if future is not None:
            self._pool.detach(cast(Future[object], future))
        if isinstance(ticket.handle, Future):
            self._settle(cast(Future[RunHandle], ticket.handle), error=error)

    def close(
        self, *, before_shutdown: Callable[[], None] | None = None, timeout_s: float = 5.0
    ) -> None:
        """Stop admission, then wait for real workers and retire cancelled placeholders."""
        self._closed.set()
        try:
            if before_shutdown is not None:
                before_shutdown()
        finally:
            self._pool.shutdown(wait=True, cancel_futures=True, timeout_s=timeout_s)
