"""Tool provider and registry interfaces."""

from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.operations.contracts import OperationStatusUpdate
from lagrange_os.harness.operations.results import OperationResultReporter
from lagrange_os.harness.tools.contracts import (
    CallCancellationResult,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)
from lagrange_os.harness.tools.device_queries import DeviceQueryPort
from lagrange_os.world_state import ScopedWorldStateReader


@dataclass(frozen=True)
class ToolRuntimeDeps:
    """Scoped world reads and the original asynchronous software result port."""

    world_state: ScopedWorldStateReader
    results: OperationResultReporter | None = None
    device_queries: DeviceQueryPort | None = None


@runtime_checkable
class ToolProvider(Protocol):
    """Agent-facing tool interface."""

    spec: ToolSpec

    def invoke_tool(
        self,
        request: ToolRequest,
        context: AgentContext,
        deps: ToolRuntimeDeps,
    ) -> ToolResponse | Awaitable[ToolResponse]: ...

    def get_operation(
        self,
        operation_id: str,
        deps: ToolRuntimeDeps,
    ) -> OperationStatusUpdate:
        """Query the original operation once using its scoped dependencies.

        The returned evidence enters the same result acceptance as pushed
        updates; a caller timeout does not release the actual provider call.
        """
        ...

    def cancel_operation(
        self,
        operation_id: str,
        reason: str | None = None,
    ) -> OperationStatusUpdate: ...

    def cancel_call(
        self,
        call_id: str,
        reason: str | None = None,
    ) -> CallCancellationResult:
        """Retain cancellation by original call id even when invoke has not entered yet."""
        ...


@runtime_checkable
class ToolRegistry(Protocol):
    """Tool registry visible to the Harness kernel."""

    def list(self) -> tuple[ToolProvider, ...]: ...
