"""Tool metadata contracts visible to AgentLoop."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import assert_json_safe

ToolInvocationMode = Literal["read_only", "harness_governed"]
ToolResultMode = Literal["sync", "async"]


@dataclass(frozen=True)
class CallCancellationResult:
    """Local call cancellation acknowledgement; it is never a physical stop proof."""

    disposition: Literal["requested", "not_dispatched", "unsupported"]
    error: StructuredError | None = None


@dataclass(frozen=True)
class ToolSpec:
    """Serializable tool description exposed through AgentContext.

    ``result_mode`` declares the Tool result lifecycle, not whether
    ``invoke_tool`` is a Python coroutine. ``sync`` tools must finish in the
    returned ``ToolResponse``. ``async`` tools must return an operation id on
    successful invocation and expose ``get_operation`` through their provider.
    """

    name: str
    description: str
    input_schema: Mapping[str, object]
    output_schema: Mapping[str, object] = field(default_factory=dict)
    invocation_mode: ToolInvocationMode = "harness_governed"
    result_mode: ToolResultMode = "sync"
    device_query: bool = False
    recovery_verification: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("ToolSpec.name must be non-empty.")
        if self.invocation_mode not in ("read_only", "harness_governed"):
            raise ValueError(f"Unsupported ToolSpec.invocation_mode: {self.invocation_mode}")
        if self.result_mode not in ("sync", "async"):
            raise ValueError(f"Unsupported ToolSpec.result_mode: {self.result_mode}")
        if type(self.device_query) is not bool or (
            self.device_query
            and (self.invocation_mode != "read_only" or self.result_mode != "async")
        ):
            raise ValueError("Device queries require a read_only async Tool.")
        if type(self.recovery_verification) is not bool or (
            self.recovery_verification
            and (self.invocation_mode != "harness_governed" or self.result_mode != "async")
        ):
            raise ValueError("Recovery verification requires a harness_governed async Tool.")
        assert_json_safe(self.input_schema)
        assert_json_safe(self.output_schema)


@dataclass(frozen=True)
class ToolRequest:
    """Governed request to invoke one agent-facing Tool.

    ``correlation_id`` links this Tool call to the Harness decision step for
    trace/debug joins. It is not an idempotency key and does not grant execution
    permission.
    """

    run_id: str
    tool_name: str
    arguments: Mapping[str, object]
    call_id: str = field(kw_only=True)
    operation_id: str | None = None
    correlation_id: str | None = None
    idempotency_key: str | None = None
    timeout_s: float | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("ToolRequest.run_id must be non-empty.")
        if not self.call_id.strip():
            raise ValueError("ToolRequest.call_id must be non-empty.")
        if not self.tool_name.strip():
            raise ValueError("ToolRequest.tool_name must be non-empty.")
        if self.operation_id is not None and not self.operation_id.strip():
            raise ValueError("ToolRequest.operation_id must be non-empty.")
        if self.timeout_s is not None and self.timeout_s <= 0:
            raise ValueError("ToolRequest.timeout_s must be greater than 0.")
        assert_json_safe(self.arguments)
        assert_json_safe(self.metadata)


@dataclass(frozen=True)
class ToolResponse:
    """Structured response from one Tool invocation.

    A successful sync response carries final ``data``. An async response identifies
    its ongoing execution with ``operation_id``; the provider reports results and
    answers explicit queries through the original invocation's result boundary.
    """

    success: bool
    data: Mapping[str, object] = field(default_factory=dict)
    operation_id: str | None = None
    error: StructuredError | None = None
    correlation_id: str | None = None

    def __post_init__(self) -> None:
        if self.success and self.error is not None:
            raise ValueError("ToolResponse.success=True cannot include error.")
        if not self.success and self.error is None:
            raise ValueError("ToolResponse.success=False requires error.")
        if self.operation_id is not None and not self.operation_id.strip():
            raise ValueError("ToolResponse.operation_id must be non-empty.")
        assert_json_safe(self.data)
