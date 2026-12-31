"""Outcome evaluation stage for the Harness run loop."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import Literal, Mapping

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.serialization import from_json_dict, to_json_dict, to_json_value
from lagrange_os.common.time import next_iso, now_iso
from lagrange_os.harness.context.builder import ContextBuilder
from lagrange_os.harness.evaluation.context import fixed_evaluation_context
from lagrange_os.harness.evaluation.contracts import EvaluationContext, RunAssessment
from lagrange_os.harness.evaluation.runner import assess_outcomes, assessment_validity_error
from lagrange_os.harness.kernel.components import HarnessComponents
from lagrange_os.harness.session.decision_groups import DecisionGroup, DecisionResult
from lagrange_os.harness.session.facts import (
    InvalidateAssessment,
    PutGroup,
    RunChanges,
    RunReadSet,
    SetAssessment,
    SetEvaluationInput,
)
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunSpec
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.session.state_port import (
    RunEvidencePending,
    RunMutationResult,
    RunRevisionConflict,
)


class _EvaluationInputObsolete(Exception):
    """Raised when control authority or planning inputs changed before input retention."""


EvaluationStatus = Literal["continue", "waiting", "succeeded", "failed"]


@dataclass(frozen=True)
class EvaluationResult:
    """Run-loop decision derived from an already materialized DecisionGroup."""

    status: EvaluationStatus
    output: Mapping[str, object] = field(default_factory=dict)
    error: StructuredError | None = None
    reason: str | None = None
    assessment: RunAssessment | None = None


@dataclass(frozen=True)
class EvaluationEngine:
    """Evaluate explicit finish results; planning eligibility belongs to Run facts."""

    components: HarnessComponents | None = None

    def evaluate_outcomes(
        self, *, spec: RunSpec, state: RunState, group: DecisionGroup
    ) -> EvaluationResult:
        """Assess one successful finish once, committing evidence behind current fences."""
        if self.components is None:
            raise RuntimeError("Outcome evaluation requires activated Runtime components.")
        components = self.components
        previous = state.latest_assessment
        with components.planning_scope() as control:
            identity = control[:2]
            if not control[2]:
                return EvaluationResult(status="continue")
        original = state.evaluation_input
        if (
            original is not None
            and original.get("finish_group_id") == group.group_id
            and (
                original.get("root_run_id"),
                original.get("control_generation"),
                original.get("input_revision"),
            )
            != (*identity, state.planning_input_revision)
        ):
            components.state_port.apply(
                state.run_id,
                RunChanges(
                    (
                        InvalidateAssessment(
                            group.group_id,
                            runtime_error(
                                "evaluation.input_changed",
                                "Outcome evidence no longer matches effective execution facts.",
                            ),
                        ),
                    ),
                    now_iso(),
                ),
            )
            components.notify_record_delivery(state.run_id)
            return EvaluationResult(status="continue", reason="evaluation_input_changed")
        try:
            assessment = (
                previous
                if previous is not None and previous.context.finish_group_id == group.group_id
                else _compute_assessment(components, spec, state, group, identity)
            )
        except (RunEvidencePending, RunRevisionConflict):
            raise
        except _EvaluationInputObsolete:
            return EvaluationResult(status="continue", reason="evaluation_input_changed")
        except Exception:  # noqa: BLE001 - neutral diagnostics at the external input boundary.
            return EvaluationResult(
                status="failed",
                error=runtime_error(
                    "evaluation.input_failed",
                    "Outcome evaluation input or configuration is invalid.",
                ),
                reason="evaluation_failed",
            )
        if assessment is None:
            return EvaluationResult(status="waiting", reason="evaluation_admission_wait")
        if assessment is not previous and not _commit_assessment(components, assessment):
            return EvaluationResult(status="continue")
        if assessment.error is not None:
            return EvaluationResult(
                status="failed", error=assessment.error, reason="evaluation_failed"
            )
        if not assessment.succeeded:
            return EvaluationResult(status="continue", reason="outcome_not_proven")
        finish = group.finish_result()
        assert finish is not None
        return EvaluationResult(
            status="succeeded",
            output=finish.result,
            reason="outcome_criteria_passed",
            assessment=assessment,
        )

    def evaluate_ready_group(
        self,
        *,
        decision_group: DecisionGroup | None,
    ) -> EvaluationResult:
        """Return the next run-loop action for the current ready group."""

        if decision_group is None:
            return EvaluationResult(status="continue")
        if decision_group.status == "pending":
            return EvaluationResult(status="continue")

        finish_result = decision_group.finish_result()
        if finish_result is None:
            return EvaluationResult(status="continue")
        return _evaluate_finish_group(decision_group, finish_result)


def _compute_assessment(
    components: HarnessComponents,
    spec: RunSpec,
    state: RunState,
    group: DecisionGroup,
    identity: tuple[str, int],
) -> RunAssessment | None:
    completed = group.evaluation.get("completion")
    assessment = (
        _retained_assessment(state, group, completed)
        if isinstance(completed, Mapping)
        else _assess_original_input(components, spec, state, group, identity)
    )
    if assessment is None:
        return None
    if assessment.error is not None and assessment.error.code == "evaluation.timeout":
        _publish_evaluation(
            components,
            state.run_id,
            group.group_id,
            {
                "timeout": {
                    "error": to_json_dict(assessment.error),
                    "observed_at": assessment.completed_at,
                }
            },
        )
    if not assessment.succeeded or not any(
        item.required and item.time_semantics == "commit" for item in assessment.criteria
    ):
        return assessment
    try:
        fresh = ContextBuilder(components).build_bounded(
            spec=spec, state=state, invocation_scope=components.resource_scope
        )
        if fresh.world_state is None or fresh.world_state_quality.status != "available":
            raise ValueError("Fresh commit evidence is unavailable.")
        facts = {"world_state": to_json_value(fresh.world_state)}
        invalid = assessment_validity_error(assessment, current_time=next_iso(), facts=facts)
    except Exception:  # noqa: BLE001 - absent fresh evidence cannot prove commit validity.
        invalid = runtime_error(
            "evaluation.evidence_unavailable", "Commit evidence could not be rechecked."
        )
    if invalid is not None:
        _publish_evaluation(
            components, state.run_id, group.group_id, {"invalidation": to_json_dict(invalid)}
        )
        return replace(assessment, invalidation_error=invalid)
    return assessment


def _retained_assessment(
    state: RunState, group: DecisionGroup, completion: Mapping[str, object]
) -> RunAssessment:
    """Rejoin a retained actual return to its immutable input, without another call."""
    original = state.evaluation_input
    if original is None or original.get("finish_group_id") != group.group_id:
        raise ValueError("Evaluation completion lost its original input.")
    digest = stable_json_hash(original)
    if digest != group.evaluation.get("input_digest"):
        raise ValueError("Evaluation completion does not match its fixed input.")
    return from_json_dict(
        {
            "evaluation_id": group.group_id,
            "context": original,
            "criteria": original["criteria"],
            "evaluation_input": original,
            "input_digest": digest,
            "results": completion["results"],
            "completed_at": completion["completed_at"],
            "error": completion["error"],
        },
        RunAssessment,
    )


def _assess_original_input(
    components: HarnessComponents,
    spec: RunSpec,
    state: RunState,
    group: DecisionGroup,
    identity: tuple[str, int],
) -> RunAssessment | None:
    original = state.evaluation_input
    if original is not None and original.get("finish_group_id") == group.group_id:
        fixed = from_json_dict(original, EvaluationContext)
    else:
        actual_context = ContextBuilder(components).build_bounded(
            spec=spec, state=state, invocation_scope=components.resource_scope
        )
        fixed = fixed_evaluation_context(actual_context, group, identity)
        original = None

    def retain(actual: Mapping[str, object]) -> RunMutationResult | None:
        if original is not None:
            if original != actual:
                raise ValueError("Evaluation continuation changed its original input.")
            return None
        return _retain_input(components, state.run_id, actual)

    return assess_outcomes(
        spec.outcome_criteria,
        components.evaluator_bindings,
        fixed,
        timeout_s=components.evaluator_timeout_s,
        invocation_scope=partial(components.computation_scope, "evaluator", group.group_id),
        on_input_fixed=retain,
    )


def _retain_input(
    components: HarnessComponents, run_id: str, actual: Mapping[str, object]
) -> RunMutationResult:
    with components.planning_scope() as control:
        if not control[2]:
            raise _EvaluationInputObsolete(
                "Evaluation authority was revoked before input admission."
            )

        current = components.state_port.read_control(run_id)
        if current.planning_input_revision != actual["input_revision"] or control[:2] != (
            actual["root_run_id"],
            actual["control_generation"],
        ):
            raise _EvaluationInputObsolete("Evaluation input became obsolete before delivery.")
        receipt = components.state_port.apply(
            run_id,
            RunChanges((SetEvaluationInput(actual),), now_iso()),
            expected_revision=current.state_revision,
        )
    components.notify_record_delivery(run_id)
    return receipt


def _publish_evaluation(
    components: HarnessComponents,
    run_id: str,
    group_id: str,
    facts: Mapping[str, object],
) -> None:
    """Retain original finish evidence until reliable delivery accepts its immutable copy."""
    _retain_evaluation_evidence(components, run_id, group_id, facts)
    components.notify_record_delivery(run_id)


def _retain_evaluation_evidence(
    components: HarnessComponents, run_id: str, group_id: str, facts: Mapping[str, object]
) -> DecisionGroup:
    """Retry only an uncommitted evidence merge, preserving its original payload and time."""
    occurred_at = now_iso()
    for attempt in range(3):
        slice_facts = components.state_port.read_facts(run_id, RunReadSet(group_ids=(group_id,)))
        current = slice_facts.control
        group = slice_facts.groups[group_id]
        if group is None:
            raise ValueError("Evaluation requires its original finish Action.")
        retained = replace(
            group,
            evaluation={**group.evaluation, **facts},
            evaluation_sequence=group.evaluation_sequence + 1,
        )
        try:
            components.state_port.apply(
                run_id,
                RunChanges((PutGroup(retained),), occurred_at),
                expected_revision=current.state_revision,
            )
            return retained
        except RunRevisionConflict:
            if attempt == 2:
                raise
    raise AssertionError("Unreachable evidence retry exit.")


def _commit_assessment(components: HarnessComponents, assessment: RunAssessment) -> bool:
    """Accept assessment evidence only against the exact current control and fact revisions."""
    fixed = assessment.context
    occurred_at = now_iso()
    with components.planning_scope() as control:
        for attempt in range(3):
            current = components.state_port.read_control(fixed.run_id)
            if current.status in TERMINAL_RUN_STATUSES:
                return False
            accepted = (
                control[2]
                and control[:2] == (fixed.root_run_id, fixed.control_generation)
                and current.planning_input_revision == fixed.input_revision
                and (not current.has_recovery or current.diagnostic_execution)
                and not current.inflight_operation_count
            )
            current_assessment = (
                assessment
                if accepted
                else replace(
                    assessment,
                    invalidation_error=runtime_error(
                        "evaluation.input_changed",
                        "Outcome evidence no longer matches effective execution facts.",
                    ),
                )
            )
            try:
                components.state_port.apply(
                    fixed.run_id,
                    RunChanges((SetAssessment(current_assessment),), occurred_at),
                    expected_revision=current.state_revision,
                )
                return accepted
            except RunRevisionConflict:
                if attempt == 2:
                    raise
    raise AssertionError("Unreachable assessment retry exit.")


def _evaluate_finish_group(
    group: DecisionGroup,
    finish_result: DecisionResult,
) -> EvaluationResult:
    if group.status == "succeeded" and finish_result.status == "succeeded":
        return EvaluationResult(
            status="succeeded",
            output=dict(finish_result.result),
            reason="finish_succeeded",
        )
    if finish_result.status == "failed":
        error = finish_result.error or runtime_error("agent.finish_failed", "Agent finish failed.")
        return EvaluationResult(
            status="failed",
            error=error,
            reason="finish_failed",
        )
    error = finish_result.error or runtime_error(
        "agent.finish_group_failed",
        "Finish decision group did not fully succeed.",
    )
    return EvaluationResult(
        status="failed",
        error=error,
        reason="finish_group_failed",
    )
