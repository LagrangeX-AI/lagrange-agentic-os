"""Commit invocation return facts before transferring its cleanup responsibility."""

from __future__ import annotations

from dataclasses import replace

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.evidence_limits import (
    MAX_EXECUTION_OUTPUT_BYTES,
    EvidenceLimitError,
    evidence_size,
)
from lagrange_os.common.serialization import to_json_value
from lagrange_os.harness.kernel.components import HarnessComponents
from lagrange_os.harness.kernel.types import ExecutionOutcome
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
)
from lagrange_os.harness.operations.results import InvocationResultPort
from lagrange_os.harness.session.decision_groups import DecisionResult


def bound_execution_outcome(outcome: ExecutionOutcome) -> ExecutionOutcome:
    """Bound returned business evidence without changing any Operation or stop fact."""
    payload = {"result": to_json_value(outcome.result), "error": to_json_value(outcome.error)}
    if evidence_size(payload) <= MAX_EXECUTION_OUTPUT_BYTES:
        return outcome
    details = EvidenceLimitError(payload, MAX_EXECUTION_OUTPUT_BYTES).details()
    return replace(
        outcome,
        status="failed",
        result={"evidence_omitted": details},
        error=StructuredError(
            code="execution.output_limit",
            message="Execution output exceeded its retained evidence budget.",
            details=details,
        ),
    )


def settle_execution_outcome(
    components: HarnessComponents,
    outcome: ExecutionOutcome,
    *,
    invocation: InvocationResultPort | None = None,
) -> ExecutionOutcome:
    """Arbitrate provider return against callbacks before invocation cleanup can resume."""
    outcome = bound_execution_outcome(outcome)
    candidate = outcome.operation_record
    if candidate is None and outcome.operation is not None:
        candidate = OperationRecord(ref=outcome.operation)
    if invocation is None:
        if candidate is not None:
            raise ValueError("Operation return requires its original invocation port.")
        return outcome
    result = None
    if invocation.action_index is not None:
        assert invocation.action_kind is not None
        result = DecisionResult(
            decision_index=invocation.action_index,
            kind=invocation.action_kind,
            status="pending" if outcome.status == "waiting" else outcome.status,
            operation=candidate.ref if candidate is not None else None,
            result=outcome.result,
            error=outcome.error,
            not_dispatched=outcome.not_dispatched,
        )
    accepted, record = invocation.settle_return(result, candidate)
    if accepted is not None:
        return replace(
            outcome,
            status="waiting" if accepted.status == "pending" else accepted.status,
            result=accepted.result,
            error=accepted.error,
            operation=None,
            operation_record=record,
            not_dispatched=accepted.not_dispatched,
        )
    return replace(outcome, operation=None, operation_record=record)
