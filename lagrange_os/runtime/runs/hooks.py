"""Bridge lock-free hook evaluation to canonical planning and dispatch admission."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from threading import Timer
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.serialization import freeze_json_mapping, from_json_dict, to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.extensions.hooks import (
    Hook,
    HookAction,
    HookCapabilities,
    HookDecision,
    HookRequest,
    HookStage,
    HookTreeStateSnapshot,
    PauseDecision,
    ProceedDecision,
    ReleaseHoldResult,
)
from lagrange_os.harness.context.actual_input import freeze_agent_context
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.hooks.contracts import HookYield
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.loop.payloads import (
    DeviceActionPayload,
    SelectEntityPayload,
    ToolCallPayload,
)
from lagrange_os.harness.session.run import RunResult
from lagrange_os.runtime.control.hook_ports import ScopedHookControl
from lagrange_os.runtime.control.hook_state import Candidate, HookState
from lagrange_os.runtime.runs.hook_callbacks import HookCallbacks, HookCallbackTimeoutError
from lagrange_os.runtime.runs.hook_clocks import HookClockProjection
from lagrange_os.runtime.runs.hook_inspection import inspection_summary

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


class RuntimeHooks:
    """Runtime-owned lifecycle of selected hooks and their original checkpoints."""

    def __init__(self, runtime: AgentRuntime) -> None:
        self.runtime = runtime
        profile = runtime._scene_profile
        caps = {
            key: profile.hook_capabilities.get(key, HookCapabilities())
            for key in profile.active_extension_ids["hook"]
        }
        self.state = HookState(
            runtime._control,
            caps,
            allow_freeze=bool(profile.allow_hook_budget_freeze),
            max_freeze_s=profile.max_hook_freeze_s,
        )
        runtime._control.hooks = self.state
        self.instances: dict[str, Hook] = {}
        self.controls = {key: ScopedHookControl(self, key) for key in caps}
        self.clocks = HookClockProjection(self)
        self.callbacks = HookCallbacks(runtime)

    def observe_deadlines(
        self,
        run_id: str,
        soft_deadline_at: str | None,
        hard_deadline_at: str | None,
        *,
        budget_version: int,
    ) -> None:
        """Record the confirmed Run deadlines for lock-local freeze admission."""
        self.clocks.deadline(run_id, soft_deadline_at, hard_deadline_at, budget_version)

    def soft_deadline_blocked(self, run_id: str, due_at: str, *, budget_version: int) -> bool:
        """A frozen tree or original unconfirmed credit excludes a stale soft expiry."""
        return self.state.clocks.blocked(run_id, due_at, budget_version)

    def parent_wait(self, run_id: str, waiting: bool, *, revision: int) -> None:
        """Reflect whether a parent can only progress through an already started child."""
        port = self.runtime._state_port
        proof = port._writer.idle_proof((run_id,))
        observed = port.read_control(run_id)
        result = (
            port._writer.use_idle_proof(
                proof, lambda: self.state.lifecycle.parent_wait(run_id, waiting)
            )
            if proof is not None and observed.state_revision == revision
            else None
        )
        if result is None:
            self.runtime._dispatcher._submit_followup(run_id)
            return
        root, current, changed = result
        if not current:
            self.runtime._dispatcher._submit_followup(run_id)
        self.clocks.sync(root)
        if changed:
            self.changed(root)

    def started(self, run_id: str) -> None:
        """Publish the reservation's immutable preset before dispatching the first worker."""
        started = self.state.lifecycle.start(run_id)
        if started is None:
            return
        root_id, presets = started
        for key, hook in self.instances.items():
            try:
                self.callbacks.call(
                    key,
                    partial(hook.on_run_started, run_id, root_id, presets.get(key)),
                    after_exit=partial(self.state.lifecycle.finished_start_callback, run_id, key),
                )
            except HookCallbackTimeoutError:
                self._fail_timeout(run_id, key, "on_run_started")
            except Exception as error:
                self._warn(key, "on_run_started", error)
        self.changed(root_id)
        parent_id = self.runtime._control.parent_run_id(run_id)
        if parent_id is not None:
            # The parent's last pass may have observed an outstanding child start.
            self.runtime._dispatcher._submit_followup(parent_id)

    def changed(self, root_id: str, event: str = "on_tree_state_changed") -> None:
        """Deliver immutable scoped projections after releasing control ownership."""
        for key, hook in self.instances.items():
            try:
                snapshot = self.state.snapshot(key, root_id)
            except KeyError:
                return  # A fully retired tree has already sent its final projection.
            callback: Callable[[HookTreeStateSnapshot], None] = getattr(hook, event)
            try:
                self.callbacks.call(key, partial(callback, snapshot))
            except Exception as error:
                # A tree broadcast can describe several siblings, or a Run already at terminal.
                self._warn(key, event, error)

    @staticmethod
    def _warn(key: str, stage: str, error: Exception) -> None:
        get_structured_logger(__name__).warning(
            "Execution hook callback failed.",
            extra=structured_log_extra(hook_id=key, stage=stage, error_type=type(error).__name__),
        )

    def _fail_timeout(self, run_id: str, hook_id: str, stage: str) -> None:
        from lagrange_os.runtime.runs.cleanup import request_run_cleanup

        local = self.runtime._control.find_snapshot(run_id)
        if local is None or local.terminal is not None or local.closing:
            return
        error = StructuredError(
            "runtime.hook.timeout",
            "Execution hook did not complete in its call budget.",
            source="runtime",
            details={"hook_id": hook_id, "stage": stage},
        )
        request_run_cleanup(
            self.runtime,
            run_id,
            candidate=RunResult(run_id, "failed", error=error, completed_at=now_iso()),
            reason="Execution hook callback timed out",
        )

    def planning_context(
        self, run_id: str, root_id: str, iteration_id: str, generation: int, input_revision: int
    ) -> AgentContext | None:
        """Reuse only the original live planning identity before any external read."""
        key = (iteration_id, generation, "before_planning", input_revision)
        previous = self.state.admission.previous(run_id, root_id, key)
        if previous.held:
            raise HookYield()
        if not previous.raw:
            return None
        original = previous.raw["context"]
        assert isinstance(original, Mapping)
        return freeze_agent_context(from_json_dict(original, AgentContext))

    def checkpoint(
        self,
        stage: HookStage,
        context: AgentContext,
        generation: int,
        decisions: tuple[AgentDecision, ...],
    ) -> AgentContext:
        """Reuse an original held candidate or evaluate its complete policy vector."""
        request = HookRequest(
            context.run_id,
            context.root_run_id,
            stage,
            0,
            tuple(_project_action(item) for item in decisions),
            tuple(
                record.error.code for record in context.terminal_operation_records if record.error
            )
            + tuple(anomaly.error.code for anomaly in context.soft_anomalies if anomaly.error),
        )
        key = (context.iteration_id, generation, stage, context.planning_input_revision)
        previous = self.state.admission.previous(request.run_id, request.root_run_id, key)
        if previous.held:
            raise HookYield()
        if not previous.admitted:
            self._admit(Candidate(key, request), context, decisions)
        return context

    def _admit(
        self, candidate: Candidate, context: AgentContext, decisions: tuple[AgentDecision, ...]
    ) -> None:
        request = candidate.request
        votes: dict[str, HookDecision] = {}
        tokens = {key: uuid4().hex for key in self.instances}
        for _ in range(8):
            versions = self.state.admission.policy_versions(request.root_run_id)
            for key, hook in self.instances.items():
                version = versions.get(key, 0)
                if key not in votes or votes[key].evaluated_policy_seq != version:
                    try:
                        votes[key] = self.callbacks.call(
                            key, partial(_evaluate, hook, replace(request, tree_policy_seq=version))
                        )
                    except HookCallbackTimeoutError:
                        self._fail_timeout(request.run_id, key, request.stage)
                        raise HookYield() from None
            if not candidate.raw and any(
                isinstance(vote, PauseDecision) for vote in votes.values()
            ):
                candidate.raw = freeze_json_mapping(
                    {
                        "context": to_json_dict(context),
                        "decisions": [to_json_dict(item) for item in decisions],
                    }
                )
                candidate.summary = inspection_summary(request, context, decisions)
            writer = self.runtime._state_port._writer
            proof = writer.idle_proof((request.run_id,))
            if request.stage == "before_planning":
                current = self.runtime._state_port.read_control(request.run_id)
                planning_eligible = (
                    current.planning_input_revision == candidate.key[3]
                    and current.planning_eligibility == "plan"
                )
            else:
                planning_eligible = True
            outcome = (
                writer.use_idle_proof(
                    proof,
                    lambda: self.state.admission.decide(
                        candidate, votes, tokens, planning_eligible=planning_eligible
                    ),
                )
                if proof is not None
                else None
            ) or "refresh"
            if outcome == "reevaluate":
                continue
            if outcome == "refresh":
                break
            if outcome == "yield":
                raise HookYield()
            if outcome == "installed":
                self.clocks.sync(request.root_run_id)
                self._arm(candidate)
                self.changed(request.root_run_id, "on_checkpoint_installed")
                self.changed(request.root_run_id)
                raise HookYield()
            return
        self.runtime._dispatcher._submit_followup(request.run_id)
        raise HookYield()

    def _arm(self, candidate: Candidate) -> None:
        for key, ref in self.state.lifecycle.idle_timers(candidate):
            due = ref.idle_deadline_monotonic
            if due is None:
                continue
            callback = self.controls[key].abort_tree_on_idle_timeout
            timer = Timer(
                max(0.0, due - monotonic()),
                callback,
                args=(ref.run_id,),
                kwargs={
                    "hold_token": ref.hold_token,
                    "expected_generation": ref.control_generation,
                },
            )
            timer.daemon = True
            if self.state.lifecycle.install_idle_timer(key, ref, timer):
                timer.start()

    def after_release(self, root_id: str, run_id: str, result: ReleaseHoldResult) -> None:
        """Perform the unique post-lock handoff assigned by a release decision."""
        if result.status == "stale_token":
            return
        if result.status == "idle_expired":
            self.expire(root_id)
            return
        self.reap(root_id)
        if result.status == "released":
            if self.state.clocks.wait_for_credit(root_id, run_id):
                return
            self.runtime._dispatcher._submit_followup(run_id)
        self.changed(root_id)

    def expire(self, root_id: str) -> None:
        """Route an authorized expired idle hold to actual Runtime cleanup."""
        from lagrange_os.runtime.runs.cleanup import request_run_cleanup

        request_run_cleanup(
            self.runtime,
            root_id,
            candidate=RunResult(
                root_id,
                "failed",
                error=runtime_error("runtime.hook.idle_expired", "Hook idle deadline expired."),
                completed_at=now_iso(),
            ),
            reason="idle_expired",
        )

    def reap(self, root_id: str) -> None:
        """Discard revoked credentials, cancel obsolete timers and wake surviving branches."""
        removed, timers, expired = self.state.lifecycle.reap(root_id)
        self.clocks.sync(root_id)
        for timer in timers:
            timer.cancel()
        if removed:
            self.changed(root_id, "on_preempted")
            self.changed(root_id)
            for run_id in removed:
                local = self.state.owner.find_snapshot(run_id)
                if (
                    local
                    and not local.blocked
                    and not local.closing
                    and local.terminal is None
                    and not expired
                ):
                    self.runtime._dispatcher._submit_followup(run_id)

    def terminal(self, run_id: str, root_id: str) -> None:
        """Retire local credentials and publish the last live tree projection."""
        self.reap(root_id)
        if not self.state.lifecycle.terminal(run_id, root_id):
            return
        self.changed(root_id, "on_run_terminal")
        self.changed(root_id)

    def close(self) -> None:
        """Cancel all tracked hook idle, freeze-cap, and budget-retry timers outside Control."""
        for timer in self.state.close():
            timer.cancel()


def _evaluate(hook: Hook, request: HookRequest) -> HookDecision:
    method = (
        hook.propose_before_planning
        if request.stage == "before_planning"
        else hook.propose_before_dispatch
    )
    try:
        decision = method(request)
        if not isinstance(decision, (PauseDecision, ProceedDecision)):
            raise TypeError("Invalid HookDecision.")
        return decision
    except Exception as exc:
        get_structured_logger(__name__).warning(
            "Execution hook evaluation failed.",
            extra=structured_log_extra(error_type=type(exc).__name__),
        )
        return ProceedDecision(request.tree_policy_seq)


def _project_action(decision: AgentDecision) -> HookAction:
    payload = decision.payload
    if isinstance(payload, (DeviceActionPayload, SelectEntityPayload)):
        return HookAction(decision.kind, payload.device_id)
    if isinstance(payload, ToolCallPayload):
        return HookAction(decision.kind, payload.tool_name)
    return HookAction(decision.kind)
