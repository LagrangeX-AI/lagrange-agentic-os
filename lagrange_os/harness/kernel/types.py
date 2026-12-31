"""Internal Harness kernel data objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.payloads import now
from lagrange_os.harness.context.contracts import ContextReadQuality
from lagrange_os.harness.governance.guardrails import GuardrailEscalationRef
from lagrange_os.harness.operations.contracts import OperationRecord, OperationRef
from lagrange_os.harness.session.decision_groups import DecisionGroup
from lagrange_os.harness.session.run import (
    TERMINAL_RUN_STATUSES,
    RunResult,
    RunSpec,
    RunStatus,
)
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.world_state import WorldState

MAX_ITERATIONS = 32


@dataclass(frozen=True)
class KernelRun:
    """Mutable-free projection needed to continue one run."""

    spec: RunSpec
    state: RunState
    world_state_snapshot: WorldState | None = None
    world_state_quality: ContextReadQuality | None = None
    state_revision: int | None = None
    control_identity: tuple[str, int] | None = None


@dataclass(frozen=True)
class KernelResult:
    """Result of running the kernel until blocked or terminal."""

    state: RunState
    result: RunResult
    approval_wait_revision: int | None = None

    @classmethod
    def build(
        cls,
        *,
        state: RunState,
        status: RunStatus,
        output: Mapping[str, object],
        error: StructuredError | None = None,
        completed_at: str | None = None,
        approval_wait_revision: int | None = None,
    ) -> KernelResult:
        """Build the serializable RunResult projection for this kernel step."""

        return cls(
            state=state,
            approval_wait_revision=approval_wait_revision,
            result=RunResult(
                run_id=state.run_id,
                status=status,
                output={
                    **output,
                    **(
                        {"outcome_assessment": state.latest_assessment.feedback()}
                        if state.latest_assessment
                        else {}
                    ),
                },
                error=error,
                completed_at=completed_at or (now() if status in TERMINAL_RUN_STATUSES else None),
                evaluation_input=state.evaluation_input,
            ),
        )

    @staticmethod
    def output(
        *,
        task_success: bool,
        governance_valid: bool,
        stage: str,
        reason: str | None = None,
        result: Mapping[str, object] | None = None,
        error: StructuredError | None = None,
        decision_group_id: str | None = None,
        pending_operations: tuple[OperationRef, ...] = (),
    ) -> dict[str, object]:
        """Return the stable JSON-safe RunResult output projection."""

        output: dict[str, object] = {
            "task_success": task_success,
            "governance_valid": governance_valid,
            "stage": stage,
        }
        if reason is not None:
            output["reason"] = reason
        if result is not None:
            output["result"] = dict(result)
        if error is not None:
            output["error_code"] = error.code
        if decision_group_id is not None:
            output["decision_group_id"] = decision_group_id
        if pending_operations:
            output["pending_operation_ids"] = tuple(
                operation.operation_id for operation in pending_operations
            )
        return output

    @staticmethod
    def success_output(result: Mapping[str, object], *, reason: str) -> dict[str, object]:
        """Return the standard successful evaluation output projection."""

        return KernelResult.output(
            task_success=True,
            governance_valid=True,
            stage="evaluation",
            reason=reason,
            result=result,
        )


@dataclass(frozen=True)
class ExecutionOutcome:
    """Result of dispatching one approved AgentDecision."""

    status: Literal["succeeded", "failed", "waiting", "uncertain"]
    result: Mapping[str, object] = field(default_factory=dict)
    operation: OperationRef | None = None
    operation_record: OperationRecord | None = None
    error: StructuredError | None = None
    not_dispatched: bool = False

    def __post_init__(self) -> None:
        if self.not_dispatched and (
            self.status != "failed"
            or self.operation is not None
            or self.operation_record is not None
        ):
            raise ValueError("Not-dispatched outcome must be failed without an Operation.")
        if (
            self.operation is not None
            and self.operation_record is not None
            and not _same_operation_identity(self.operation, self.operation_record.ref)
        ):
            raise ValueError(
                "ExecutionOutcome operation facts must have the same immutable identity."
            )


@dataclass(frozen=True)
class GuardrailOutcome:
    """Execution gate result before side effects.

    ``group`` is the reviewed group ready for execution when status is
    ``allowed``. When status is ``escalation_required``, ``group`` is the
    checkpoint-safe proposal to resume after escalation operations resolve and
    ``escalation_refs`` is the review-local escalation ledger.
    """

    status: Literal["allowed", "denied", "escalation_required"]
    group: DecisionGroup | None = None
    error: StructuredError | None = None
    escalation_refs: tuple[GuardrailEscalationRef, ...] = ()


def _same_operation_identity(left: OperationRef, right: OperationRef) -> bool:
    return (
        left.operation_id == right.operation_id
        and left.run_id == right.run_id
        and left.kind == right.kind
        and left.operation_name == right.operation_name
        and left.target_id == right.target_id
        and left.target_description == right.target_description
        and left.decision_group_id == right.decision_group_id
        and left.decision_index == right.decision_index
        and left.idempotency_key == right.idempotency_key
        and left.device_id == right.device_id
        and left.dispatch_epoch == right.dispatch_epoch
    )
