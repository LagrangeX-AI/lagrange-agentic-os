"""Validate a fixed successful assessment before local terminal qualification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Mapping

from lagrange_os.common.bounded_call import bounded_call
from lagrange_os.common.errors import StructuredError
from lagrange_os.common.evidence_limits import (
    MAX_TERMINAL_WORLD_BYTES,
    EvidenceLimitError,
    evidence_size,
)
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.payloads import error_payload
from lagrange_os.common.serialization import to_json_dict, to_json_value
from lagrange_os.common.time import now_iso
from lagrange_os.harness.context.contracts import ContextReadQuality
from lagrange_os.harness.evaluation.contracts import RunAssessment
from lagrange_os.harness.evaluation.runner import assessment_validity_error
from lagrange_os.harness.session.facts import RunFactSlice
from lagrange_os.world_state import WorldState

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def current_finish_input(facts: RunFactSlice, generation: int) -> bool:
    """Only a successful assessment for this exact input may wait for execution."""
    assessment = facts.header.latest_assessment
    return (
        assessment is not None
        and assessment.succeeded
        and assessment.context.input_revision == facts.header.planning_input_revision
        and assessment.context.control_generation == generation
    )


def check_finish_evidence(
    runtime: AgentRuntime,
    run_id: str,
    assessment: RunAssessment | None,
    facts: RunFactSlice,
) -> Literal["pending"] | StructuredError | Mapping[str, object] | None:
    """Read necessary evidence outside control; the exact version is rechecked at qualification."""
    if (
        assessment is None
        or not assessment.succeeded
        or facts.header.latest_assessment != assessment
    ):
        return _error("outcome_unproven", "Success requires the exact current complete assessment.")
    local = runtime._control.snapshot(run_id)
    fixed = assessment.context
    if not runtime._control.execution_permitted(run_id) or (
        fixed.root_run_id,
        fixed.control_generation,
    ) != (
        local.root_run_id,
        local.generation,
    ):
        return _error(
            "control_invalidated", "The original assessment has lost execution authority."
        )
    if facts.header.planning_input_revision != fixed.input_revision:
        return _error("input_changed", "New facts supersede the original assessment input.")
    invalid = assessment_validity_error(assessment, current_time=now_iso())
    if invalid is not None:
        return invalid
    if facts.control.inflight_operation_count or local.fenced_device_ids:
        return "pending"
    if not any(item.required and item.time_semantics == "commit" for item in assessment.criteria):
        return None
    components = runtime._components[run_id]

    def read() -> WorldState:
        with components.terminal_read_scope(local.generation) as permitted:
            if not permitted:
                raise RuntimeError("Original terminal evidence reader is unavailable.")
            return components.world_state_reader.get_world_state()

    try:
        world = bounded_call(
            read, facts.header.controls.call_timeout_s, name=f"commit-evidence-{run_id}"
        )
        encoded = to_json_dict(world)
    except Exception:
        return _error("evidence_unavailable", "Required commit evidence could not be rechecked.")
    error = assessment_validity_error(
        assessment, current_time=now_iso(), facts={"world_state": encoded}
    )
    return error if error is not None else encoded


def terminal_world_snapshot(
    assessment: RunAssessment | None, verified_world: Mapping[str, object] | None
) -> Mapping[str, object]:
    """Project only this qualification's evidence. Display never calls a WorldState reader."""
    captured_at = now_iso()
    encoded = verified_world
    selection = "commit_evidence" if verified_world is not None else "unavailable"
    if encoded is None and assessment is not None:
        fixed = assessment.context
        quality = fixed.facts.get("world_state_quality")
        sample = to_json_value(fixed.facts.get("world_state"))
        if (
            isinstance(quality, Mapping)
            and quality.get("status") == "available"
            and isinstance(sample, Mapping)
        ):
            encoded = sample
            selection = "evaluation_input"
            captured_at = fixed.fixed_at

    error: StructuredError | None = None
    if encoded is None:
        error = StructuredError(
            "world_state.terminal_read.unavailable",
            "No verified world snapshot belongs to this terminal decision.",
            source="runtime",
        )
    elif evidence_size(payload := {"world_state": encoded}) > MAX_TERMINAL_WORLD_BYTES:
        error = StructuredError(
            "world_state.terminal_read.output_limit",
            "Terminal display snapshot exceeded its evidence budget.",
            details=EvidenceLimitError(payload, MAX_TERMINAL_WORLD_BYTES).details(),
        )
        encoded = None
    status: Literal["available", "missing"] = "available" if encoded is not None else "missing"
    return {
        "status": status,
        "world_state": encoded,
        "world_state_quality": to_json_value(
            ContextReadQuality(status, "world_state", error=error)
        ),
        "error": error_payload(error),
        "captured_at": captured_at,
        "selection": selection,
        "schema": "lagrange_os.WorldState.v1",
        "mapping_version": "lagrange_os.context.v1",
        "digest": stable_json_hash({"world_state": encoded}),
    }


def _error(reason: str, message: str) -> StructuredError:
    return StructuredError(f"runtime.finish.{reason}", message, source="runtime")
