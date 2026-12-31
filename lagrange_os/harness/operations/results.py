"""Original-operation result ports shared by synchronous returns and provider callbacks."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from types import TracebackType
from typing import TYPE_CHECKING, Literal, Protocol, overload

from lagrange_os.common.errors import StructuredError
from lagrange_os.harness.evaluation.contracts import RunAssessment

if TYPE_CHECKING:
    from lagrange_os.harness.session.facts import RegisterApproval
    from lagrange_os.harness.session.state_port import RunMutationResult
    from lagrange_os.harness.tools.contracts import ToolRequest
    from lagrange_os.harness.tools.device_queries import DeviceQueryPort

from lagrange_os.harness.loop.decision import DecisionKind
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
)
from lagrange_os.harness.session.decision_groups import DecisionResult


@dataclass(frozen=True)
class OperationResultReceipt:
    """Exact arbitration receipt; pending never acknowledges a durable provider fact."""

    disposition: Literal["applied", "duplicate", "stale", "conflict", "pending", "rejected"]
    record: OperationRecord | None
    committed_revision: int | None
    commit_id: str | None = None


class OperationResultReporter(Protocol):
    """A provider receives authority for only its original Operation and source binding."""

    @property
    def operation(self) -> OperationRef:
        """Return the immutable Runtime-issued identity bound before invocation."""
        ...

    def report(self, update: OperationStatusUpdate) -> OperationResultReceipt:
        """Submit original source evidence; never invent a local provider revision."""
        ...


class InvocationResultPort(Protocol):
    """Explicit original invocation returned by the execution admission scope."""

    @property
    def call_id(self) -> str:
        """Identity delivered to the provider before its original invocation."""
        ...

    @property
    def action_index(self) -> int | None:
        """Original business index; control tasks have no Action result."""
        ...

    @property
    def action_kind(self) -> DecisionKind | None:
        """Original admitted business decision kind."""
        ...

    def reporter(self, operation: OperationRef) -> OperationResultReporter:
        """Bind a provider callback before entering the original external call."""
        ...

    def device_queries(self, request: ToolRequest) -> DeviceQueryPort:
        """Bind a declared read-only query Tool to its original admitted request."""
        ...

    def settle_return(
        self,
        result: DecisionResult | None,
        record: OperationRecord | None,
    ) -> tuple[DecisionResult | None, OperationRecord | None]:
        """Commit the original return before releasing actual-call responsibility."""
        ...


class InvocationScope(Protocol):
    """One original admission; asynchronous entry leaves sibling Actions free to advance."""

    def __enter__(self) -> InvocationResultPort | None: ...

    async def __aenter__(self) -> InvocationResultPort | None: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None: ...


class ExecutionScope(Protocol):
    """Admit an Action by execution identity or an approval by its reviewed registration."""

    @overload
    def __call__(
        self,
        execution: str,
        operation: OperationRef | None,
        group_id: str | None,
        *,
        control_handle: object | None = None,
    ) -> InvocationScope: ...

    @overload
    def __call__(
        self,
        execution: RegisterApproval,
        *,
        request: Mapping[str, object],
        control_handle: object | None,
    ) -> InvocationScope: ...


class ComputationResultPort(Protocol):
    """Retain an actual model return against its exact original computation input."""

    def retain_proposal(
        self, candidate_output: Mapping[str, object] | None, error: StructuredError | None = None
    ) -> None:
        """Retain the original planner return or error before proposal admission."""
        ...

    def retain_assessment(self, assessment: RunAssessment) -> None:
        """Retain the evaluator's original assessment before any terminal decision."""
        ...


class ComputationScope(Protocol):
    """Claim a confirmed original input; None resumes an evaluator's retained submission."""

    def __call__(
        self, kind: Literal["planner", "evaluator"], call_id: str, receipt: RunMutationResult | None
    ) -> AbstractContextManager[ComputationResultPort | None]: ...
