"""AgentLoop decision proposal contract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypeVar, cast

from lagrange_os.common.errors import StructuredError
from lagrange_os.harness.devices.contracts import DeviceCapabilityGrant, DeviceFailureResponse
from lagrange_os.harness.loop.payloads import (
    AskHumanPayload,
    DecisionPayload,
    DecisionPayloadProtocol,
    DelegatePayload,
    DeviceActionPayload,
    FinishPayload,
    OperationControlPayload,
    SelectEntityPayload,
    SignalPayload,
    ToolCallPayload,
    WaitPayload,
    WaitRequirement,
    payload_from_mapping,
    payload_to_mapping,
)

DecisionKind = Literal[
    "tool_call",
    "device_action",
    "select_entity",
    "delegate",
    "ask_human",
    "finish",
    "wait",
    "signal",
    "query_operation",
    "cancel_operation",
]

_PayloadT = TypeVar("_PayloadT", bound=DecisionPayloadProtocol)


@dataclass(frozen=True)
class AgentDecision:
    """Proposal returned by AgentLoop before governed execution."""

    kind: DecisionKind
    payload: DecisionPayload | Mapping[str, object]
    reason: str | None = None
    idempotency_key: str | None = None
    timeout_s: float | None = None

    def __post_init__(self) -> None:
        if self.kind == "wait" and (
            self.reason is None
            or not self.reason.strip()
            or self.timeout_s is not None
            or self.idempotency_key is not None
        ):
            raise ValueError("AgentDecision(wait) requires reason and forbids execution metadata.")
        if self.kind == "signal" and (
            self.timeout_s is not None or self.idempotency_key is not None
        ):
            raise ValueError("Signal uses its message_id and Run control budget.")
        if self.timeout_s is not None and self.timeout_s <= 0:
            raise ValueError("AgentDecision.timeout_s must be greater than 0.")
        payload = self._normalize_payload()
        object.__setattr__(self, "payload", payload)

    @classmethod
    def query_operation(cls, target_action_id: str, *, reason: str | None = None) -> AgentDecision:
        """Request one bounded owner query without allocating execution capacity."""
        return cls("query_operation", OperationControlPayload(target_action_id), reason=reason)

    @classmethod
    def cancel_operation(cls, target_action_id: str, *, reason: str | None = None) -> AgentDecision:
        """Request cancellation; acceptance does not prove the original work stopped."""
        return cls("cancel_operation", OperationControlPayload(target_action_id), reason=reason)

    @classmethod
    def signal(
        cls,
        *,
        target: str,
        message_id: str,
        name: str,
        work_item: str,
        round_id: str,
        schema_version: str,
        payload: Mapping[str, object],
        wait_ref: str | None = None,
    ) -> AgentDecision:
        """Propose durable delivery on a direct parent/child edge."""
        return cls(
            "signal",
            SignalPayload(
                target, message_id, name, work_item, round_id, schema_version, payload, wait_ref
            ),
        )

    @classmethod
    def wait(cls, *, reason: str, waiting_for: tuple[WaitRequirement, ...] = ()) -> AgentDecision:
        """Wait for an existing effective input source without creating execution."""
        return cls(kind="wait", payload=WaitPayload(waiting_for), reason=reason)

    @classmethod
    def tool_call(
        cls,
        tool_name: str,
        *,
        arguments: Mapping[str, object] | None = None,
        reason: str | None = None,
        idempotency_key: str | None = None,
        timeout_s: float | None = None,
    ) -> AgentDecision:
        """Create a governed Tool call proposal with JSON object arguments."""

        return cls(
            kind="tool_call",
            payload=ToolCallPayload(
                tool_name=tool_name, arguments={} if arguments is None else arguments
            ),
            reason=reason,
            idempotency_key=idempotency_key,
            timeout_s=timeout_s,
        )

    @classmethod
    def device_action(
        cls,
        capability: str,
        device_id: str,
        *,
        params: Mapping[str, object] | None = None,
        constraints: Mapping[str, object] | None = None,
        effect_question: str | None = None,
        failure_response: DeviceFailureResponse | None = None,
        recovery_of: str | None = None,
        approval_deadline_at: str | None = None,
        recovery_cause: StructuredError | None = None,
        reason: str | None = None,
        idempotency_key: str | None = None,
        timeout_s: float | None = None,
    ) -> AgentDecision:
        """Propose a device action, optionally retaining the failure that prompted recovery."""

        return cls(
            kind="device_action",
            payload=DeviceActionPayload(
                capability=capability,
                device_id=device_id,
                params={} if params is None else params,
                constraints={} if constraints is None else constraints,
                effect_question=effect_question,
                failure_response=failure_response,
                recovery_of=recovery_of,
                approval_deadline_at=approval_deadline_at,
                recovery_cause=recovery_cause,
            ),
            reason=reason,
            idempotency_key=idempotency_key,
            timeout_s=timeout_s,
        )

    @classmethod
    def select_entity(
        cls,
        device_id: str,
        *,
        reason: str | None = None,
        idempotency_key: str | None = None,
        timeout_s: float | None = None,
    ) -> AgentDecision:
        """Create a governed proposal to bind one Runtime device to the Run."""

        return cls(
            kind="select_entity",
            payload=SelectEntityPayload(device_id=device_id),
            reason=reason,
            idempotency_key=idempotency_key,
            timeout_s=timeout_s,
        )

    @classmethod
    def ask_human(
        cls,
        question: str,
        *,
        options: tuple[str, ...] = (),
        reason: str | None = None,
    ) -> AgentDecision:
        """Create a human-input proposal."""

        return cls(
            kind="ask_human",
            payload=AskHumanPayload(question=question, options=options),
            reason=reason,
        )

    @classmethod
    def delegate(
        cls,
        sub_agent: str,
        *,
        goal: str,
        inputs: Mapping[str, object] | None = None,
        grants: tuple[DeviceCapabilityGrant, ...] = (),
        reason: str | None = None,
        timeout_s: float | None = None,
    ) -> AgentDecision:
        """Create a governed sub-agent delegation proposal."""

        return cls(
            kind="delegate",
            payload=DelegatePayload(
                sub_agent=sub_agent,
                goal=goal,
                inputs=inputs or {},
                grants=grants,
            ),
            reason=reason,
            timeout_s=timeout_s,
        )

    @classmethod
    def finish_succeeded(
        cls,
        result: Mapping[str, object] | None = None,
        *,
        reason: str | None = None,
    ) -> AgentDecision:
        """Create a successful terminal proposal."""

        return cls(
            kind="finish",
            payload=FinishPayload(status="succeeded", result=result or {}),
            reason=reason,
        )

    @classmethod
    def finish_failed(
        cls,
        reason: str,
        *,
        error: StructuredError | None = None,
    ) -> AgentDecision:
        """Create an agent-declared failed terminal proposal."""

        return cls(
            kind="finish",
            payload=FinishPayload(status="failed", reason=reason, error=error),
            reason=reason,
        )

    def payload_mapping(self) -> dict[str, object]:
        """Return a JSON-safe mapping projection for events and checkpoints."""

        return payload_to_mapping(cast(DecisionPayload, self.payload))

    def to_event_payload(self) -> dict[str, object]:
        """Return the stable event payload projection for this proposal."""

        payload: dict[str, object] = {
            "kind": self.kind,
            "payload": self.payload_mapping(),
            "idempotency_key": self.idempotency_key,
            "timeout_s": self.timeout_s,
        }
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    def require_payload(self, payload_type: type[_PayloadT]) -> _PayloadT:
        """Return payload typed as ``payload_type`` or raise for contract drift."""

        if not isinstance(self.payload, payload_type):
            raise TypeError(f"AgentDecision({self.kind}) payload must be {payload_type.__name__}.")
        return self.payload

    def _normalize_payload(self) -> DecisionPayload:
        if self.kind not in {
            "tool_call",
            "device_action",
            "select_entity",
            "delegate",
            "ask_human",
            "finish",
            "wait",
            "signal",
            "query_operation",
            "cancel_operation",
        }:
            raise ValueError(f"Unsupported AgentDecision.kind: {self.kind}")
        if isinstance(self.payload, Mapping):
            return payload_from_mapping(self.kind, self.payload)
        payload = self.payload
        expected_type = _payload_type_for_kind(self.kind)
        if not isinstance(payload, expected_type):
            raise TypeError(f"AgentDecision({self.kind}) payload must be {expected_type.__name__}.")
        return payload


def _payload_type_for_kind(kind: DecisionKind) -> type[DecisionPayloadProtocol]:
    mapping: dict[str, type[DecisionPayloadProtocol]] = {
        "tool_call": ToolCallPayload,
        "device_action": DeviceActionPayload,
        "select_entity": SelectEntityPayload,
        "delegate": DelegatePayload,
        "ask_human": AskHumanPayload,
        "finish": FinishPayload,
        "wait": WaitPayload,
        "signal": SignalPayload,
        "query_operation": OperationControlPayload,
        "cancel_operation": OperationControlPayload,
    }
    return mapping[kind]
