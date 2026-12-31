"""Immutable outcome evidence; execution authority remains with Runtime."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Literal, Protocol

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import freeze_json_mapping
from lagrange_os.common.time import normalize_iso

CriterionStatus = Literal["passed", "failed", "uncertain"]
CriterionTimeSemantics = Literal["snapshot", "commit", "history"]


@dataclass(frozen=True)
class OutcomeCriterion:
    """Trusted success condition; commit conditions name the evidence to recheck.

    Snapshot conditions prove only the fixed input instant. Commit conditions
    additionally require a validity deadline and unchanged named evidence.
    History conditions require authorized interval evidence, not current values.
    """

    criterion_id: str
    criterion_type: str
    required: bool
    specification: Mapping[str, object]
    time_semantics: CriterionTimeSemantics = "snapshot"
    evidence_paths: tuple[str, ...] = ()
    observed_at_path: str | None = None
    max_age_s: float | None = None

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, str) and value.strip()
            for value in (self.criterion_id, self.criterion_type)
        ):
            raise ValueError("Criterion identity and type must be non-empty.")
        if type(self.required) is not bool:
            raise TypeError("OutcomeCriterion.required must be bool.")
        if self.time_semantics not in {"snapshot", "commit", "history"}:
            raise ValueError("Unsupported criterion time semantics.")
        if self.time_semantics == "commit" and not self.evidence_paths:
            raise ValueError("Commit criteria must declare the evidence paths to recheck.")
        if self.time_semantics == "commit" and (
            self.observed_at_path is None
            or not self.observed_at_path.startswith("/world_state/")
            or self.max_age_s is None
            or not isfinite(self.max_age_s)
            or self.max_age_s <= 0
        ):
            raise ValueError(
                "Commit criteria require a source timestamp path and finite positive max_age_s."
            )
        if any(not path.startswith("/world_state/") for path in self.evidence_paths):
            raise ValueError("Commit evidence paths must reference scoped world_state fields.")
        object.__setattr__(self, "specification", freeze_json_mapping(self.specification))
        object.__setattr__(self, "evidence_paths", tuple(self.evidence_paths))


def validate_outcome_criteria(criteria: tuple[OutcomeCriterion, ...]) -> None:
    """Reject missing required goals, duplicate identities and untyped conditions."""
    if not isinstance(criteria, tuple) or not all(
        isinstance(item, OutcomeCriterion) for item in criteria
    ):
        raise TypeError("Run outcome_criteria must be a tuple of OutcomeCriterion values.")
    if not any(item.required for item in criteria):
        raise ValueError("Run requires at least one required outcome criterion.")
    if len({item.criterion_id for item in criteria}) != len(criteria):
        raise ValueError("Outcome criterion IDs must be unique within the Run.")


@dataclass(frozen=True)
class EvaluationContext:
    """Fixed allowed evidence and local fences, without executable dependencies."""

    run_id: str
    finish_group_id: str
    input_revision: int
    root_run_id: str
    control_generation: int
    fixed_at: str
    facts: Mapping[str, object]

    def __post_init__(self) -> None:
        if not self.run_id or not self.finish_group_id or not self.root_run_id:
            raise ValueError("EvaluationContext requires original Run and finish identities.")
        if self.input_revision < 0 or self.control_generation < 0:
            raise ValueError("EvaluationContext revisions must be nonnegative.")
        object.__setattr__(
            self, "fixed_at", normalize_iso(self.fixed_at, "EvaluationContext.fixed_at")
        )
        object.__setattr__(self, "facts", freeze_json_mapping(self.facts))


@dataclass(frozen=True)
class CriterionAssessment:
    """One criterion's evidence decision; core stamps provider provenance."""

    criterion_id: str
    status: CriterionStatus
    evidence: Mapping[str, object] = field(default_factory=dict)
    error: StructuredError | None = None
    valid_until: str | None = None
    evaluator_id: str = ""
    evaluator_version: str = ""
    evaluator_config_hash: str = ""
    input_digest: str = ""

    def __post_init__(self) -> None:
        if not self.criterion_id.strip() or self.status not in {"passed", "failed", "uncertain"}:
            raise ValueError("Criterion assessment requires a valid identity and status.")
        if self.status == "passed" and self.error is not None:
            raise ValueError("Passed criterion cannot contain an error.")
        object.__setattr__(self, "evidence", freeze_json_mapping(self.evidence))
        if self.error is not None:
            object.__setattr__(
                self, "error", replace(self.error, details=freeze_json_mapping(self.error.details))
            )
        if self.valid_until is not None:
            object.__setattr__(
                self,
                "valid_until",
                normalize_iso(self.valid_until, "CriterionAssessment.valid_until"),
            )


class Evaluator(Protocol):
    """Run-scoped provider; evaluation is read-only and may not execute actions."""

    criterion_types: tuple[str, ...]

    def validate_criterion(self, criterion: OutcomeCriterion) -> None:
        """Reject invalid type-specific specification before the Run executes."""
        ...

    def evaluate(
        self, criteria: tuple[OutcomeCriterion, ...], context: EvaluationContext
    ) -> tuple[CriterionAssessment, ...]:
        """Assess exactly the requested IDs using only the supplied authorized evidence."""
        ...


@dataclass(frozen=True)
class EvaluatorBinding:
    """Activated provider, provenance and optional construction-validated criteria.

    Validated criteria freeze the route and specification used for this Run;
    they do not read mutable provider routing properties during evaluation.
    """

    provider_id: str
    version: str
    config_hash: str
    evaluator: Evaluator
    validated_criteria: tuple[OutcomeCriterion, ...] | None = None


@dataclass(frozen=True)
class RunAssessment:
    """Current evaluation evidence and success candidate, never a terminal decision."""

    evaluation_id: str
    context: EvaluationContext
    criteria: tuple[OutcomeCriterion, ...]
    results: tuple[CriterionAssessment, ...]
    evaluation_input: Mapping[str, object]
    input_digest: str
    completed_at: str
    error: StructuredError | None = None
    invalidation_error: StructuredError | None = None

    def __post_init__(self) -> None:
        validate_outcome_criteria(self.criteria)
        if self.evaluation_id != self.context.finish_group_id:
            raise ValueError("Assessment identity must match its original finish group.")
        if not isinstance(self.results, tuple) or not all(
            isinstance(item, CriterionAssessment) for item in self.results
        ):
            raise TypeError("Assessment results must be typed immutable values.")
        for name in ("error", "invalidation_error"):
            error = getattr(self, name)
            if error is not None:
                object.__setattr__(
                    self, name, replace(error, details=freeze_json_mapping(error.details))
                )
        object.__setattr__(self, "evaluation_input", freeze_json_mapping(self.evaluation_input))
        object.__setattr__(
            self, "completed_at", normalize_iso(self.completed_at, "RunAssessment.completed_at")
        )

    @property
    def succeeded(self) -> bool:
        """Require complete coverage and every required condition passed."""
        results = {item.criterion_id: item for item in self.results}
        return (
            self.error is None
            and self.invalidation_error is None
            and set(results) == {item.criterion_id for item in self.criteria}
            and all(
                results[item.criterion_id].status == "passed"
                for item in self.criteria
                if item.required
            )
        )

    def feedback(self) -> Mapping[str, object]:
        """Project bounded findings without recursively including prior actual inputs."""
        from lagrange_os.common.serialization import to_json_value

        return freeze_json_mapping(
            {
                "evaluation_id": self.evaluation_id,
                "input_digest": self.input_digest,
                "results": to_json_value(self.results),
                "error": to_json_value(self.error or self.invalidation_error),
            }
        )
