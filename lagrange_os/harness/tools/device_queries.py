"""Restricted physical reads belonging to an admitted asynchronous Tool Operation."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Protocol, cast

from lagrange_os.harness.operations.contracts import OperationRecord, OperationStatusUpdate
from lagrange_os.harness.tools.contracts import ToolResponse


@dataclass(frozen=True)
class DeviceQueryContext:
    """Current ordinary query input for one independently stopped original device action.

    This detached read grants no execution permission. A grant-free ordinary
    diagnostic delegation retains its JSON value as ``inputs.device_query_source``;
    the query port rechecks the canonical source, ancestry and physical binding.
    """

    root_run_id: str
    scene_id: str
    scene_epoch: int
    control_generation: int
    original_operation: OperationRecord


@dataclass(frozen=True)
class DeviceQueryRequest:
    """Pin one described read to original evidence and current query authority.

    The containing Tool Action retains these inputs before dispatch. This request
    never grants motion, sampling, cancellation or a new device binding.
    """

    root_run_id: str
    scene_id: str
    scene_epoch: int
    control_generation: int
    source_run_id: str
    source_operation_id: str
    capability: str
    timeout_s: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "root_run_id",
            "scene_id",
            "source_run_id",
            "source_operation_id",
            "capability",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"DeviceQueryRequest.{name} must be non-empty.")
        for name in ("scene_epoch", "control_generation"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"DeviceQueryRequest.{name} must be positive.")
        if self.timeout_s is not None and (
            isinstance(self.timeout_s, bool) or not isfinite(self.timeout_s) or self.timeout_s <= 0
        ):
            raise ValueError("Device query timeout must be finite and positive.")

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "DeviceQueryRequest":
        """Validate the exact JSON inputs retained by the original query Tool Action."""
        required = {
            "root_run_id",
            "scene_id",
            "scene_epoch",
            "control_generation",
            "source_run_id",
            "source_operation_id",
            "capability",
        }
        if not required.issubset(payload) or set(payload) - required - {"timeout_s"}:
            raise ValueError("Device query requires exact source and authority fields only.")
        return cls(
            cast(str, payload["root_run_id"]),
            cast(str, payload["scene_id"]),
            cast(int, payload["scene_epoch"]),
            cast(int, payload["control_generation"]),
            cast(str, payload["source_run_id"]),
            cast(str, payload["source_operation_id"]),
            cast(str, payload["capability"]),
            cast(float | None, payload.get("timeout_s")),
        )


class DeviceQueryPort(Protocol):
    """Runtime-issued authority for exactly the containing Tool's fixed query.

    Results use that new Tool Operation and original asynchronous result port.
    Repeated calls must not resubmit; late evidence keeps its original identity.
    """

    def execute(self) -> ToolResponse:
        """Submit the admitted read once, returning its original Operation identity."""
        ...

    def get_operation(self) -> OperationStatusUpdate:
        """Read the same submitted query identity; never submit another capability."""
        ...
