"""Bounded read-only evaluation with real provider invocation ownership."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future, TimeoutError
from contextlib import AbstractContextManager
from contextvars import copy_context
from dataclasses import replace
from datetime import timedelta
from math import isfinite
from threading import Event, Thread

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.evidence_limits import (
    MAX_ACTUAL_INPUT_BYTES,
    MAX_EVALUATION_OUTPUT_BYTES,
    EvidenceLimitError,
    evidence_size,
)
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import freeze_json_mapping, to_json_dict, to_json_value
from lagrange_os.common.time import next_iso, parse_iso
from lagrange_os.harness.evaluation.contracts import (
    CriterionAssessment,
    EvaluationContext,
    EvaluatorBinding,
    OutcomeCriterion,
    RunAssessment,
    validate_outcome_criteria,
)
from lagrange_os.harness.operations.results import ComputationResultPort
from lagrange_os.harness.session.state_port import (
    RunEvidencePending,
    RunMutationResult,
    RunRevisionConflict,
)

MAX_EVIDENCE_BYTES = 65536


class EvaluatorResponseError(ValueError):
    """The provider returned an incomplete or invalid assessment set."""


def validate_evaluators(
    criteria: tuple[OutcomeCriterion, ...], bindings: tuple[EvaluatorBinding, ...]
) -> tuple[EvaluatorBinding, ...]:
    """Validate and freeze routes/specifications within the caller's provider scope."""
    validate_outcome_criteria(criteria)
    routes = _routes(bindings)
    for criterion in criteria:
        if criterion.criterion_type not in routes:
            raise ValueError(f"No evaluator covers criterion type {criterion.criterion_type}.")
        routes[criterion.criterion_type].evaluator.validate_criterion(criterion)
    return tuple(
        replace(
            binding,
            validated_criteria=tuple(
                item for item in criteria if routes[item.criterion_type] is binding
            ),
        )
        for binding in bindings
    )


def validate_evaluators_bounded(
    criteria: tuple[OutcomeCriterion, ...],
    bindings: tuple[EvaluatorBinding, ...],
    *,
    timeout_s: float,
    invocation_scope: Callable[[], AbstractContextManager[bool]],
) -> tuple[EvaluatorBinding, ...]:
    """Bound construction validation while its actual worker retains resource ownership."""
    if not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Evaluator timeout must be finite and positive.")
    future: Future[tuple[EvaluatorBinding, ...]] = Future()
    abandoned = Event()

    def validate() -> None:
        try:
            with invocation_scope() as allowed:
                if not allowed or abandoned.is_set():
                    raise ValueError("Evaluator construction authority was invalidated.")
                configured = validate_evaluators(criteria, bindings)
            future.set_result(configured)
        except Exception as exc:  # Provider validation failure remains owned by this worker.
            future.set_exception(exc)

    producer_context = copy_context()
    Thread(
        target=producer_context.run, args=(validate,), name="evaluator-validation", daemon=True
    ).start()
    try:
        return future.result(timeout=timeout_s)
    except TimeoutError:
        abandoned.set()
        raise


def _routes(bindings: tuple[EvaluatorBinding, ...]) -> dict[str, EvaluatorBinding]:
    routes: dict[str, EvaluatorBinding] = {}
    for binding in bindings:
        if not binding.provider_id or not binding.version or not binding.config_hash:
            raise ValueError("Evaluator requires actual provider provenance.")
        kinds = binding.evaluator.criterion_types
        if not kinds or not isinstance(kinds, tuple):
            raise ValueError("Evaluator criterion_types must be a nonempty tuple.")
        for kind in kinds:
            if not isinstance(kind, str) or not kind.strip() or kind in routes:
                raise ValueError("Evaluator criterion_type routes must be unique and nonempty.")
            routes[kind] = binding
    return routes


def assess_outcomes(
    criteria: tuple[OutcomeCriterion, ...],
    bindings: tuple[EvaluatorBinding, ...],
    context: EvaluationContext,
    *,
    timeout_s: float,
    invocation_scope: Callable[
        [RunMutationResult | None], AbstractContextManager[ComputationResultPort | None]
    ],
    on_input_fixed: Callable[[Mapping[str, object]], RunMutationResult | None],
) -> RunAssessment | None:
    """Compute outside owner locks; timed-out workers remain registered until return.

    Production passes Runtime computation_scope. A worker retains its actual
    return even after caller timeout. A declined claim returns None without
    calling a provider or manufacturing an assessment. The caller resumes the
    original fixed input after its control dependency changes.
    """
    if not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Evaluator timeout must be finite and positive.")
    validate_outcome_criteria(criteria)
    actual = _evaluation_input(criteria, bindings, context)
    input_receipt = on_input_fixed(freeze_json_mapping(actual))
    digest = stable_json_hash(actual)
    future: Future[RunAssessment | None] = Future()

    def assessment(
        results: tuple[CriterionAssessment, ...] = (), error: StructuredError | None = None
    ) -> RunAssessment:
        return RunAssessment(
            context.finish_group_id, context, criteria, results, actual, digest, next_iso(), error
        )

    def evaluate() -> None:
        try:
            with invocation_scope(input_receipt) as allowed:
                if not allowed:
                    future.set_result(None)
                    return
                try:
                    completed = assessment(_evaluate(criteria, bindings, context, digest))
                except (RunEvidencePending, RunRevisionConflict):
                    raise
                except EvidenceLimitError as exc:
                    completed = assessment(
                        error=StructuredError(
                            code="evaluation.output_limit",
                            message="Evaluator output exceeded its aggregate budget.",
                            details=exc.details(),
                        )
                    )
                except EvaluatorResponseError:
                    completed = assessment(
                        error=_error(
                            "evaluation.invalid_response",
                            "Evaluator response violated its contract.",
                        )
                    )
                except Exception:  # noqa: BLE001 - neutral provider boundary.
                    completed = assessment(
                        error=_error("evaluation.provider_failed", "Outcome evaluator failed.")
                    )
                # The actual invocation owns report handoff even after timeout.
                allowed.retain_assessment(completed)
                future.set_result(completed)
        except Exception as exc:  # Retention failures remain visible to the waiting owner.
            future.set_exception(exc)

    producer_context = copy_context()
    Thread(
        target=producer_context.run, args=(evaluate,), name=f"outcome-{context.run_id}", daemon=True
    ).start()
    try:
        return future.result(timeout=timeout_s)
    except TimeoutError:
        return assessment(
            error=_error("evaluation.timeout", "Outcome evaluation exceeded its deadline.")
        )
    except (RunEvidencePending, RunRevisionConflict):
        raise
    except Exception:  # noqa: BLE001 - no third-party messages cross this boundary.
        return assessment(error=_error("evaluation.provider_failed", "Outcome evaluator failed."))


def _evaluation_input(
    criteria: tuple[OutcomeCriterion, ...],
    bindings: tuple[EvaluatorBinding, ...],
    context: EvaluationContext,
) -> dict[str, object]:
    """Freeze the complete calculation evidence budget before provider entry."""
    actual = {
        "input_format_version": 1,
        "input_schema": "lagrange_os.EvaluationContext.v1",
        "mapping_version": "lagrange_os.context.v1",
        **to_json_dict(context),
        "criteria": to_json_value(criteria),
        "evaluators": [
            {
                "provider_id": item.provider_id,
                "version": item.version,
                "config_hash": item.config_hash,
            }
            for item in bindings
        ],
    }
    if evidence_size(actual) > MAX_ACTUAL_INPUT_BYTES:
        raise EvidenceLimitError(actual, MAX_ACTUAL_INPUT_BYTES)
    return actual


def _evaluate(
    criteria: tuple[OutcomeCriterion, ...],
    bindings: tuple[EvaluatorBinding, ...],
    context: EvaluationContext,
    digest: str,
) -> tuple[CriterionAssessment, ...]:
    configured = tuple(item for binding in bindings for item in binding.validated_criteria or ())
    if any(binding.validated_criteria is None for binding in bindings) or stable_json_hash(
        {"criteria": sorted(configured, key=lambda item: item.criterion_id)}
    ) != stable_json_hash({"criteria": sorted(criteria, key=lambda item: item.criterion_id)}):
        bindings = validate_evaluators(criteria, bindings)
    results: dict[str, CriterionAssessment] = {}
    for binding in bindings:
        selected = binding.validated_criteria or ()
        if not selected:
            continue
        response = binding.evaluator.evaluate(selected, context)
        if not isinstance(response, tuple) or not all(
            isinstance(item, CriterionAssessment) for item in response
        ):
            raise EvaluatorResponseError("Evaluator must return typed assessments.")
        ids = [item.criterion_id for item in response]
        if len(set(ids)) != len(ids) or set(ids) != {item.criterion_id for item in selected}:
            raise EvaluatorResponseError("Evaluator IDs must exactly match requested criteria.")
        for item in response:
            criterion = next(value for value in selected if value.criterion_id == item.criterion_id)
            item = _temporal_assessment(criterion, item, context)
            results[item.criterion_id] = replace(
                item,
                evaluator_id=binding.provider_id,
                evaluator_version=binding.version,
                evaluator_config_hash=binding.config_hash,
                input_digest=digest,
            )
    output = {"results": to_json_value(tuple(results[item.criterion_id] for item in criteria))}
    if evidence_size(output) > MAX_EVALUATION_OUTPUT_BYTES:
        raise EvidenceLimitError(output, MAX_EVALUATION_OUTPUT_BYTES)
    return tuple(results[item.criterion_id] for item in criteria)


def _temporal_assessment(
    criterion: OutcomeCriterion, result: CriterionAssessment, context: EvaluationContext
) -> CriterionAssessment:
    if result.status != "passed" or criterion.time_semantics == "snapshot":
        return result
    if criterion.time_semantics == "history":
        return replace(
            result,
            status="uncertain",
            error=_error(
                "evaluation.missing_history_evidence",
                "Current values do not prove an authorized historical interval.",
            ),
        )
    try:
        for path in criterion.evidence_paths:
            evidence_at_path(context.facts, path)
    except (KeyError, IndexError, ValueError):
        return replace(
            result,
            status="uncertain",
            error=_error("evaluation.evidence_missing", "Required commit evidence is absent."),
        )
    try:
        source_time = evidence_at_path(context.facts, criterion.observed_at_path or "")
        if not isinstance(source_time, str):
            raise ValueError("Source timestamp must be text.")
        source_deadline = parse_iso(source_time, "source_time") + timedelta(
            seconds=criterion.max_age_s or 0
        )
        fixed_at = parse_iso(context.fixed_at, "fixed_at")
        if parse_iso(source_time, "source_time") > fixed_at or source_deadline <= fixed_at:
            raise ValueError("Source evidence is stale or from the future.")
        # Providers may tighten validity, never renew source freshness.
        deadline = (
            min(source_deadline, parse_iso(result.valid_until, "valid_until"))
            if result.valid_until
            else source_deadline
        )
        if deadline <= fixed_at:
            raise ValueError("Source validity expired.")
    except (KeyError, IndexError, ValueError, TypeError):
        return replace(
            result,
            status="uncertain",
            error=_error(
                "evaluation.validity_missing",
                "Commit evidence has no valid source timestamp or remaining freshness.",
            ),
        )
    return replace(result, valid_until=deadline.isoformat())


def evidence_at_path(facts: Mapping[str, object], path: str) -> object:
    """Resolve a trusted JSON pointer; absent or null evidence is never proof."""
    value: object = facts
    for part in path.split("/")[1:]:
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, Mapping):
            value = value[key]
        elif isinstance(value, (tuple, list)):
            value = value[int(key)]
        else:
            raise KeyError(path)
    if value is None:
        raise KeyError(path)
    return value


def assessment_validity_error(
    assessment: RunAssessment, *, current_time: str, facts: Mapping[str, object] | None = None
) -> StructuredError | None:
    """Recheck only required commit evidence, preserving snapshot semantics."""
    results = {item.criterion_id: item for item in assessment.results}
    for criterion in assessment.criteria:
        if not criterion.required or criterion.time_semantics != "commit":
            continue
        result = results.get(criterion.criterion_id)
        if (
            result is None
            or result.valid_until is None
            or parse_iso(result.valid_until, "valid_until")
            <= parse_iso(current_time, "current_time")
        ):
            return _error(
                "evaluation.evidence_expired", "Required outcome evidence expired before commit."
            )
        if facts is None:
            continue
        try:
            refreshed_time = evidence_at_path(facts, criterion.observed_at_path or "")
            original_time = evidence_at_path(
                assessment.context.facts, criterion.observed_at_path or ""
            )
            if not isinstance(refreshed_time, str) or not isinstance(original_time, str):
                raise ValueError("Missing source timestamp.")
            refreshed = parse_iso(refreshed_time, "observed_at")
            if (
                not parse_iso(original_time, "original_observed_at")
                <= refreshed
                <= parse_iso(current_time, "current_time")
            ):
                raise ValueError("Source evidence moved backwards or into the future.")
        except (KeyError, IndexError, ValueError, TypeError):
            return _error(
                "evaluation.evidence_changed", "Commit evidence lost its source freshness."
            )
        for path in criterion.evidence_paths:
            try:
                if evidence_at_path(facts, path) == evidence_at_path(
                    assessment.context.facts, path
                ):
                    continue
            except (KeyError, IndexError, ValueError):
                pass
            return _error(
                "evaluation.evidence_changed",
                "Required commit evidence changed or became unavailable.",
            )
    return None


def _error(code: str, message: str) -> StructuredError:
    return StructuredError(code=code, message=message, source="evaluator")
