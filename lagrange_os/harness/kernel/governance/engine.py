"""Guardrail gate for Harness decision groups."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.ids import new_global_id
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.time import now_iso
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.governance.guardrails import (
    GuardrailEscalationRef,
    GuardrailReviewRequest,
    GuardrailReviewResult,
)
from lagrange_os.harness.kernel.components import HarnessComponents
from lagrange_os.harness.kernel.governance.admission import (
    constrain_decision,
    static_admission_result,
    validate_decision_group_admission,
)
from lagrange_os.harness.kernel.governance.approval import build_escalation_outcome
from lagrange_os.harness.kernel.governance.escalation import (
    DecisionReview,
    EscalationCandidate,
    EscalationResolution,
    approval_scope_error,
    approval_scope_violated,
    denied_outcome,
    escalation_status,
    review_escalation,
)
from lagrange_os.harness.kernel.types import GuardrailOutcome
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.session.decision_groups import DecisionGroup, decision_action_id
from lagrange_os.harness.session.facts import (
    PutGroup,
    RetireUnissuedDecisions,
    RunChanges,
    RunReadSet,
)
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.session.state_port import RunRevisionConflict


class GuardrailEngine:
    """Run structural admission and GuardrailPolicy checks before side effects."""

    def __init__(self, components: HarnessComponents, diagnostics: RuntimeDiagnostics) -> None:
        self.components = components
        self.diagnostics = diagnostics

    def review_group(
        self,
        *,
        raw_decisions: object,
        context: AgentContext,
        control_identity: tuple[str, int] | None = None,
        group_id: str | None = None,
    ) -> GuardrailOutcome:
        """Admit and review one raw AgentLoop decision group."""
        state_port = getattr(self.components, "state_port", None)
        scope_fn = getattr(state_port, "progression_read_scope", None)
        if callable(scope_fn):
            with scope_fn(context.run_id):
                return self._review_group_entry(
                    raw_decisions=raw_decisions,
                    context=context,
                    control_identity=control_identity,
                    group_id=group_id,
                )
        return self._review_group_entry(
            raw_decisions=raw_decisions,
            context=context,
            control_identity=control_identity,
            group_id=group_id,
        )

    def _review_group_entry(
        self,
        *,
        raw_decisions: object,
        context: AgentContext,
        control_identity: tuple[str, int] | None = None,
        group_id: str | None = None,
    ) -> GuardrailOutcome:

        admitted = self._admit_raw_decisions(
            raw_decisions=raw_decisions,
            context=context,
        )
        if isinstance(admitted, StructuredError):
            return GuardrailOutcome(status="denied", error=admitted)
        if group_id is not None:
            canonical = self.components.state_port.read_group(context.run_id, group_id)
            admitted = canonical or replace(admitted, group_id=group_id)
        if control_identity is not None:
            admitted = replace(
                admitted,
                iteration_id=context.iteration_id,
                root_run_id=control_identity[0],
                control_generation=control_identity[1],
            )
        if control_identity is not None:
            try:
                invalidated = self._save_review_candidate(
                    admitted, admitted, context, reviewed=False
                )
            except (TypeError, ValueError) as exc:
                return GuardrailOutcome(
                    status="denied",
                    error=runtime_error(
                        "guardrail.dispatch_state_invalid",
                        str(exc),
                    ),
                )
            if invalidated is not None:
                return invalidated
        # A new progression owner rechecks the original pure policy input. It
        # must not apply constraints a second time to already narrowed values.
        return self._review_group(
            group=replace(admitted, effective_decisions=admitted.decisions), context=context
        )

    def resume_group(
        self,
        *,
        group: DecisionGroup,
        approved: tuple[GuardrailEscalationRef, ...],
        context: AgentContext,
    ) -> GuardrailOutcome:
        """Reapply policies after every paused approval has been confirmed."""

        self.diagnostics.emit(
            context.run_id,
            "guardrail_review_resumed",
            {"decision_group_id": group.group_id},
        )
        return self._review_group(
            group=replace(group, effective_decisions=group.decisions),
            context=context,
            escalations=approved,
        )

    def review_escalation_status(
        self,
        *,
        group: DecisionGroup,
        escalations: tuple[GuardrailEscalationRef, ...],
        state: RunState,
    ) -> EscalationResolution:
        """Return whether all escalations in a paused Guardrail review are clear.

        Resolution uses current Run facts, including results accepted from
        original callbacks and explicit queries between resume attempts.
        """

        for escalation in escalations:
            resolution = escalation_status(
                escalation=escalation,
                group_id=group.group_id,
                state=state,
            )
            if resolution != "resolved":
                return resolution
        return "resolved"

    def _admit_raw_decisions(
        self,
        *,
        raw_decisions: object,
        context: AgentContext,
    ) -> DecisionGroup | StructuredError:
        admission_error = validate_decision_group_admission(
            raw_decisions,
            context,
        )
        if admission_error is not None:
            return admission_error
        raw_tuple = cast(tuple[object, ...], raw_decisions)
        decisions = tuple(cast(AgentDecision, item) for item in raw_tuple)
        group = DecisionGroup(
            group_id=new_global_id("dg"), decisions=decisions, created_at=now_iso()
        )
        self.diagnostics.emit(
            context.run_id,
            "agent_decision_proposed",
            group.to_proposed_event_payload(),
        )
        return group

    def _review_group(
        self,
        *,
        group: DecisionGroup,
        context: AgentContext,
        escalations: tuple[GuardrailEscalationRef, ...] = (),
    ) -> GuardrailOutcome:
        current_group = group
        current_escalations = escalations
        max_passes = len(group.decisions) * max(1, len(self.components.guardrail_policies)) + 2
        for _ in range(max_passes):
            outcome = self._review_group_pass(
                group=current_group,
                context=context,
                escalations=current_escalations,
            )
            if outcome.status != "allowed" or not outcome.escalation_refs or outcome.group is None:
                return outcome
            if len(outcome.escalation_refs) <= len(current_escalations):
                return outcome
            current_escalations = outcome.escalation_refs
            current_group = replace(outcome.group, effective_decisions=group.decisions)
        return denied_outcome(
            diagnostics=self.diagnostics,
            context=context,
            error=runtime_error(
                "policy.escalation_not_resolved",
                "Guardrail escalation chain exceeded synchronous resolution limit.",
            ),
            policy_result=None,
        )

    def _review_group_pass(
        self,
        *,
        group: DecisionGroup,
        context: AgentContext,
        escalations: tuple[GuardrailEscalationRef, ...] = (),
    ) -> GuardrailOutcome:
        reviewed_decisions: list[AgentDecision] = []
        candidates: list[EscalationCandidate] = []
        for index, decision in enumerate(group.effective_decisions):
            reviewed = self._review_decision(
                decision=decision,
                decision_index=index,
                group_id=group.group_id,
                context=context,
                escalations=escalations,
            )
            reviewed_decisions.append(reviewed.decision)
            if reviewed.status == "denied":
                self.diagnostics.emit(
                    context.run_id,
                    "decision_review_denied",
                    {
                        "action_id": decision_action_id(group.group_id, index),
                        "stage": "guardrail",
                        "operation_name": decision.kind,
                        "error_code": reviewed.error.code if reviewed.error else "policy.denied",
                    },
                )
                return denied_outcome(
                    diagnostics=self.diagnostics,
                    context=context,
                    error=reviewed.error,
                    policy_result=reviewed.policy_result,
                )
            if reviewed.candidate is not None:
                candidates.append(reviewed.candidate)
        reviewed_group = group.bind_reviewed(tuple(reviewed_decisions), context.run_devices)
        scope_violated = approval_scope_violated(
            escalations=escalations, reviewed_decisions=tuple(reviewed_decisions)
        )
        persist_group = (
            replace(reviewed_group, governance_approved=True)
            if not candidates and not scope_violated
            else reviewed_group
        )
        invalidated = self._commit_reviewed_group(group, persist_group, context, escalations)
        if invalidated is not None:
            return invalidated
        if scope_violated:
            return denied_outcome(
                diagnostics=self.diagnostics,
                context=context,
                error=approval_scope_error(),
                policy_result=None,
            )
        if candidates:
            return build_escalation_outcome(
                components=self.components,
                diagnostics=self.diagnostics,
                group=reviewed_group,
                context=context,
                escalations=escalations,
                candidates=tuple(candidates),
            )
        self.diagnostics.emit(
            context.run_id,
            "guardrail_review_allowed",
            {"decision_group_id": group.group_id},
        )
        return GuardrailOutcome(status="allowed", group=persist_group)

    def _commit_reviewed_group(
        self,
        group: DecisionGroup,
        reviewed_group: DecisionGroup,
        context: AgentContext,
        approved: tuple[GuardrailEscalationRef, ...],
    ) -> GuardrailOutcome | None:
        """Persist reviewed parameters only while the original control identity is valid."""
        if group.root_run_id is None:
            return None
        return self._save_review_candidate(
            group, reviewed_group, context, reviewed=True, approved=approved
        )

    def _save_review_candidate(
        self,
        group: DecisionGroup,
        candidate: DecisionGroup,
        context: AgentContext,
        *,
        reviewed: bool,
        approved: tuple[GuardrailEscalationRef, ...] = (),
    ) -> GuardrailOutcome | None:
        """Retry only a fixed candidate; version conflicts never repeat policy I/O."""
        occurred_at = now_iso()
        for attempt in range(3):
            with self.components.planning_scope() as control:
                facts = self.components.state_port.read_facts(
                    context.run_id, RunReadSet(group_ids=(group.group_id,))
                )
                source = facts.control
                latest = facts.groups[group.group_id]
                if (
                    (latest is not None and latest.dispatch_closed)
                    or (approved and facts.header.guardrail_review_escalations != approved)
                    or not control[2]
                    or control[:2] != (group.root_run_id, group.control_generation)
                ):
                    error = runtime_error(
                        "runtime.control_invalidated",
                        "Group control identity is no longer current.",
                    )
                    changes = RunChanges(
                        (RetireUnissuedDecisions((group.group_id,), error),), occurred_at
                    )
                    outcome = GuardrailOutcome(status="denied", group=group, error=error)
                else:
                    if latest is not None and (
                        latest.decisions != group.decisions
                        or latest.effective_decisions
                        not in (group.effective_decisions, candidate.effective_decisions)
                    ):
                        return GuardrailOutcome(
                            status="denied",
                            group=latest,
                            error=runtime_error(
                                "guardrail.review_conflict",
                                "Review cannot replace previously fixed effective decisions.",
                            ),
                        )
                    retained = (
                        candidate
                        if latest is None
                        else replace(
                            candidate,
                            results=latest.results,
                            dispatch_started=latest.dispatch_started,
                            dispatch_closed=latest.dispatch_closed,
                        )
                    )
                    if latest is not None and (
                        replace(retained, governance_approved=latest.governance_approved) == latest
                    ):
                        return None
                    changes = RunChanges((PutGroup(retained, reviewed=reviewed),), occurred_at)
                    outcome = None
                try:
                    self.components.state_port.apply(
                        context.run_id,
                        changes,
                        expected_revision=source.state_revision,
                    )
                except RunRevisionConflict:
                    if attempt == 2:
                        raise
                    continue
                return outcome
        return None

    def _review_decision(
        self,
        *,
        decision: AgentDecision,
        decision_index: int,
        group_id: str,
        context: AgentContext,
        escalations: tuple[GuardrailEscalationRef, ...],
    ) -> DecisionReview:
        skip_simulation_risk = False
        for policy in self.components.guardrail_policies:
            result = policy.review(
                GuardrailReviewRequest(
                    run_id=context.run_id,
                    agent_context=context,
                    decision=decision,
                    correlation_id=context.iteration_id,
                )
            )
            self.diagnostics.emit(
                context.run_id,
                "policy_checked",
                {"policy_id": result.policy_id, "decision": result.decision},
            )
            reviewed = self._apply_review_result(
                result=result,
                decision=decision,
                decision_index=decision_index,
                group_id=group_id,
                context=context,
                escalations=escalations,
            )
            if reviewed.status == "allowed":
                if reviewed.decision != decision:
                    skip_simulation_risk = False
                elif result.skip_simulation_risk_approval:
                    skip_simulation_risk = True
                decision = reviewed.decision
                continue
            return reviewed
        static_result = static_admission_result(
            decision=decision,
            context=context,
            group_id=group_id,
            decision_index=decision_index,
            has_human_task_provider=self.components.human_task_provider is not None,
            skip_simulation_risk_approval=skip_simulation_risk,
        )
        if static_result is not None:
            return self._apply_review_result(
                result=static_result,
                decision=decision,
                decision_index=decision_index,
                group_id=group_id,
                context=context,
                escalations=escalations,
            )
        return DecisionReview(status="allowed", decision=decision)

    def _apply_review_result(
        self,
        *,
        result: GuardrailReviewResult,
        decision: AgentDecision,
        decision_index: int,
        group_id: str,
        context: AgentContext,
        escalations: tuple[GuardrailEscalationRef, ...],
    ) -> DecisionReview:
        if result.decision == "allow":
            return DecisionReview(status="allowed", decision=decision)
        if result.decision == "deny":
            return DecisionReview(
                status="denied",
                decision=decision,
                error=result.error,
                policy_result=result,
            )
        if result.decision == "constrain":
            try:
                constrained = constrain_decision(decision, result.constraints)
            except (TypeError, ValueError):
                return DecisionReview(
                    status="denied",
                    decision=decision,
                    error=runtime_error(
                        "policy.invalid_constraint",
                        "Guardrail constraints violate the admitted decision contract.",
                    ),
                    policy_result=result,
                )
            self.diagnostics.emit(
                context.run_id,
                "policy_constrained",
                {
                    "policy_id": result.policy_id,
                    "reason": result.reason,
                    "constraints": dict(result.constraints),
                    "decision_group_id": group_id,
                    "decision_index": decision_index,
                    "before": decision.to_event_payload(),
                    "after": constrained.to_event_payload(),
                },
            )
            return DecisionReview(status="allowed", decision=constrained)
        if result.decision == "escalate":
            return review_escalation(
                result=result,
                decision=decision,
                decision_index=decision_index,
                escalations=escalations,
            )
        return DecisionReview(
            status="denied",
            decision=decision,
            error=StructuredError(
                code="policy.unsupported_decision",
                message=f"Unsupported guardrail decision: {result.decision}",
                source="harness.guardrails",
                details={"policy_id": result.policy_id},
            ),
            policy_result=result,
        )
