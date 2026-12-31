"""Execution and outcome reduction for admitted AgentDecision groups.

GuardrailEngine owns raw proposal admission. This module dispatches admitted
groups once and reduces indexed ExecutionOutcome values into DecisionGroup
lifecycle facts. The session package owns the
serializable DecisionGroup model and its pure result/status transitions.
"""

from __future__ import annotations

import asyncio
import inspect
from concurrent.futures import TimeoutError
from dataclasses import dataclass
from typing import Mapping

from lagrange_os.common.bounded_call import bounded_call
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.time import now_iso
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.kernel.execution import ExecutionEngine
from lagrange_os.harness.kernel.types import ExecutionOutcome
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.operations.contracts import OperationRecord, OperationRef
from lagrange_os.harness.session.decision_groups import (
    DecisionGroup,
    DecisionResult,
    DecisionResultStatus,
)
from lagrange_os.harness.session.state_port import RunDispatchPending


@dataclass(frozen=True)
class DecisionGroupRunResult:
    """Kernel-normalized result of running one guarded DecisionGroup."""

    group: DecisionGroup
    outcomes: tuple[ExecutionOutcome, ...]
    pending_operation_records: tuple[OperationRecord, ...] = ()
    terminal_operation_records: tuple[OperationRecord, ...] = ()
    capacity_waiting: bool = False

    @property
    def pending_operations(self) -> tuple[OperationRef, ...]:
        """Project owner-routing refs from canonical pending records."""

        return tuple(record.ref for record in self.pending_operation_records)

    @property
    def waiting(self) -> bool:
        """Return whether first dispatch created pending operations."""

        return bool(self.pending_operation_records)


def unissued_decision_indexes(group: DecisionGroup) -> tuple[int, ...]:
    """Keep original indexes; an approval result is not the business dispatch."""
    if group.dispatch_closed:
        return ()
    settled = {
        result.decision_index
        for result in group.results
        if result.operation is None or result.operation.kind != "approval"
    }
    return tuple(
        index
        for index in range(len(group.effective_decisions))
        if index not in group.dispatch_started and index not in settled
    )


@dataclass(frozen=True)
class _ChildRunResult:
    index: int
    outcome: ExecutionOutcome


class DecisionGroupRunner:
    """Run child decision lifecycles with bounded inter-child concurrency."""

    def __init__(self, execution: ExecutionEngine) -> None:
        self.execution = execution

    def run(
        self,
        *,
        group: DecisionGroup,
        context: AgentContext,
        max_parallel_dispatches: int = 1,
    ) -> DecisionGroupRunResult:
        """Run one guarded group until it is pending, failed, or complete."""

        if max_parallel_dispatches <= 0:
            raise ValueError("max_parallel_dispatches must be positive.")
        if group.effective_decisions[0].kind in {"query_operation", "cancel_operation"}:
            return _run_group_awaitable_sync(
                self._run_group(group=group, context=context, max_parallel_dispatches=1)
            )
        budget = context.decision_constraints.call_timeout_s
        try:
            return bounded_call(
                lambda: _run_group_awaitable_sync(
                    self._run_group(
                        group=group,
                        context=context,
                        max_parallel_dispatches=max_parallel_dispatches,
                    )
                ),
                budget,
                name="lagrange-dispatch",
            )
        except TimeoutError:
            latest = self.execution.components.state_port.read_group(context.run_id, group.group_id)
            if latest is None:
                raise ValueError("Timed-out dispatch lost its original admitted group.")
            outcome = ExecutionOutcome(
                status="failed",
                error=runtime_error(
                    "execution.call_timeout",
                    "Dispatch call exceeded its budget; invocation drain remains owned.",
                ),
            )
            # Waiting for the group timed out; this is not evidence that any
            # Action failed or never dispatched. Runtime owns the cutoff and
            # retirement, including claims made after this canonical read.
            return DecisionGroupRunResult(group=latest, outcomes=(outcome,))

    async def _run_group(
        self,
        *,
        group: DecisionGroup,
        context: AgentContext,
        max_parallel_dispatches: int,
    ) -> DecisionGroupRunResult:
        semaphore = asyncio.Semaphore(max_parallel_dispatches)

        async def run_child(index: int, decision: AgentDecision) -> _ChildRunResult | None:
            async with semaphore:
                try:
                    return await self._run_child(
                        decision=decision,
                        context=context,
                        group_id=group.group_id,
                        decision_index=index,
                    )
                except RunDispatchPending:
                    # Capacity does not create an Action result. Other admitted
                    # siblings keep their actual stacks and settle normally.
                    return None

        child_results = tuple(
            await asyncio.gather(
                *(
                    run_child(index, group.effective_decisions[index])
                    for index in unissued_decision_indexes(group)
                ),
                return_exceptions=True,
            )
        )
        # A sibling waiting on its original confirmed intent keeps its stack
        # even when another sibling encounters unresolved storage evidence.
        for result in child_results:
            if isinstance(result, BaseException):
                raise result
        ordered_children = tuple(
            sorted(
                (item for item in child_results if isinstance(item, _ChildRunResult)),
                key=lambda item: item.index,
            )
        )
        outcomes = tuple(item.outcome for item in ordered_children)
        outcomes_by_index = {item.index: item.outcome for item in ordered_children}
        results = _decision_results_from_execution_outcomes(group, outcomes_by_index)
        reduced = group.with_replaced_results(
            results, occurred_at=now_iso()
        ).with_run_action_devices(context.run_devices)
        operation_records = tuple(
            record
            for outcome in outcomes
            if (record := _operation_record_from_outcome(outcome)) is not None
        )
        pending_operation_records = tuple(
            record for record in operation_records if record.ref.status == "pending"
        )
        terminal_operation_records = tuple(
            record for record in operation_records if record.ref.status != "pending"
        )
        return DecisionGroupRunResult(
            group=reduced,
            outcomes=outcomes,
            pending_operation_records=pending_operation_records,
            terminal_operation_records=terminal_operation_records,
            capacity_waiting=any(item is None for item in child_results),
        )

    async def _run_child(
        self,
        *,
        decision: AgentDecision,
        context: AgentContext,
        group_id: str,
        decision_index: int,
    ) -> _ChildRunResult:
        outcome = await self.execution.execute_one(
            decision,
            context,
            group_id=group_id,
            decision_index=decision_index,
        )
        return _ChildRunResult(index=decision_index, outcome=outcome)


def _operation_record_from_outcome(
    outcome: ExecutionOutcome,
) -> OperationRecord | None:
    if outcome.operation_record is not None:
        return outcome.operation_record
    if outcome.operation is not None:
        return OperationRecord(ref=outcome.operation)
    return None


def _decision_results_from_execution_outcomes(
    group: DecisionGroup,
    outcomes_by_index: Mapping[int, ExecutionOutcome],
) -> tuple[DecisionResult, ...]:
    """Return per-child DecisionResult values aligned to group decision indexes."""

    results: list[DecisionResult] = []
    previous = {result.decision_index: result for result in group.results}
    for index, decision in enumerate(group.effective_decisions):
        outcome = outcomes_by_index.get(index)
        if outcome is None:
            if index in previous:
                results.append(previous[index])
            continue
        results.append(
            DecisionResult(
                decision_index=index,
                kind=decision.kind,
                status=_decision_result_status_from_execution(outcome.status),
                operation=(
                    outcome.operation_record.ref
                    if outcome.operation_record is not None
                    else (outcome.operation if outcome.operation is not None else None)
                ),
                result=dict(outcome.result),
                error=outcome.error,
                not_dispatched=outcome.not_dispatched,
            )
        )
    return tuple(results)


def _decision_result_status_from_execution(
    status: str,
) -> DecisionResultStatus:
    """Map execution status into persisted child-result lifecycle status.

    ``waiting`` is a runtime dispatch signal; the stored DecisionResult remains
    ``pending`` until the operation reaches a terminal status.
    """

    if status == "waiting":
        return "pending"
    if status == "succeeded":
        return "succeeded"
    if status == "failed":
        return "failed"
    return "uncertain"


def _run_group_awaitable_sync(coro: object) -> DecisionGroupRunResult:
    if not inspect.isawaitable(coro):
        raise TypeError("DecisionGroupRunner.run expected an awaitable coroutine.")
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)  # type: ignore[arg-type]
    raise RuntimeError("DecisionGroupRunner.run cannot run inside an active event loop.")
