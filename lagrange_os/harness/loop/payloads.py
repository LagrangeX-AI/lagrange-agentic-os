"""Typed AgentDecision payload contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, TypeVar, cast, runtime_checkable

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import (
    assert_json_safe,
    freeze_json_mapping,
    from_json_dict,
    to_json_value,
)
from lagrange_os.harness.devices.contracts import DeviceCapabilityGrant, DeviceFailureResponse
from lagrange_os.harness.loop.signals import SignalPayload, WaitRequirement


@runtime_checkable
class DecisionPayloadProtocol(Protocol):
    """Common protocol for typed AgentDecision payloads."""

    def to_mapping(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class ToolCallPayload:
    """Proposal payload for governed Tool execution."""

    tool_name: str
    arguments: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty(self.tool_name, "ToolCallPayload.tool_name")
        _assert_json_mapping(self.arguments, "ToolCallPayload.arguments")

    def to_mapping(self) -> dict[str, object]:
        return {"tool_name": self.tool_name, "arguments": dict(self.arguments)}


@dataclass(frozen=True)
class DeviceActionPayload:
    """Proposal payload for governed device capability execution."""

    capability: str
    device_id: str
    params: Mapping[str, object] = field(default_factory=dict)
    constraints: Mapping[str, object] = field(default_factory=dict)
    effect_question: str | None = field(default=None, metadata={"omit_none": True})
    failure_response: DeviceFailureResponse | None = field(
        default=None, metadata={"omit_none": True}
    )
    recovery_of: str | None = field(default=None, metadata={"omit_none": True})
    approval_deadline_at: str | None = field(default=None, metadata={"omit_none": True})
    recovery_cause: StructuredError | None = field(default=None, metadata={"omit_none": True})

    def __post_init__(self) -> None:
        if self.recovery_of is not None:
            _require_non_empty(self.recovery_of, "recovery_of")
            if self.effect_question or self.failure_response:
                raise ValueError("A recovery cannot initiate another recovery or effect review.")
        if self.approval_deadline_at is not None:
            _require_non_empty(self.approval_deadline_at, "approval_deadline_at")
        if self.recovery_cause is not None:
            cause = self.recovery_cause
            if not isinstance(cause, StructuredError):
                raise TypeError("A recovery cause must be a StructuredError.")
            if (
                not self.recovery_of
                or cause.details.get("operation_id", self.recovery_of) != self.recovery_of
            ):
                raise ValueError("A recovery cause must refer to its original operation.")
            if "recovery_error" in cause.details or "recovery_of" in cause.details:
                raise ValueError("Recovery outcome fields are reserved for the runtime.")
            object.__setattr__(
                self, "recovery_cause", replace(cause, details=freeze_json_mapping(cause.details))
            )
        _require_non_empty(self.capability, "DeviceActionPayload.capability")
        _require_non_empty(self.device_id, "DeviceActionPayload.device_id")
        _assert_json_mapping(self.params, "DeviceActionPayload.params")
        _assert_json_mapping(self.constraints, "DeviceActionPayload.constraints")
        if self.effect_question is not None:
            _require_non_empty(self.effect_question, "effect_question")
            if len(self.effect_question.encode()) > 2048:
                raise ValueError("Invalid original device effect question.")

    def to_mapping(self) -> dict[str, object]:
        """Encode proposal fields for review and persistence, omitting absent metadata."""
        payload: dict[str, object] = {
            "capability": self.capability,
            "device_id": self.device_id,
            "params": dict(self.params),
        }
        if self.effect_question is not None:
            payload["effect_question"] = self.effect_question
        if self.failure_response is not None:
            payload["failure_response"] = to_json_value(self.failure_response)
        if self.recovery_of is not None:
            payload["recovery_of"] = self.recovery_of
        if self.approval_deadline_at is not None:
            payload["approval_deadline_at"] = self.approval_deadline_at
        if self.recovery_cause is not None:
            payload["recovery_cause"] = to_json_value(self.recovery_cause)
        if self.constraints:
            payload["constraints"] = dict(self.constraints)
        return payload


@dataclass(frozen=True)
class SelectEntityPayload:
    """Proposal payload for selecting one Runtime device as a Run Entity."""

    device_id: str

    def __post_init__(self) -> None:
        _require_non_empty(self.device_id, "SelectEntityPayload.device_id")

    def to_mapping(self) -> dict[str, object]:
        return {"device_id": self.device_id}


@dataclass(frozen=True)
class AskHumanPayload:
    """Proposal payload for asking a human for guidance."""

    question: str
    options: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty(self.question, "AskHumanPayload.question")
        for option in self.options:
            _require_non_empty(option, "AskHumanPayload.options[]")

    def to_mapping(self) -> dict[str, object]:
        return {"question": self.question, "options": tuple(self.options)}


@dataclass(frozen=True)
class DelegatePayload:
    """Proposal payload for governed sub-agent delegation."""

    sub_agent: str
    goal: str
    inputs: Mapping[str, object] = field(default_factory=dict)
    grants: tuple[DeviceCapabilityGrant, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty(self.sub_agent, "DelegatePayload.sub_agent")
        _require_non_empty(self.goal, "DelegatePayload.goal")
        _assert_json_mapping(self.inputs, "DelegatePayload.inputs")
        if not all(isinstance(grant, DeviceCapabilityGrant) for grant in self.grants):
            raise TypeError("DelegatePayload.grants must contain DeviceCapabilityGrant values.")
        device_ids = tuple(grant.device_id for grant in self.grants)
        if len(set(device_ids)) != len(device_ids):
            raise ValueError("DelegatePayload.grants must contain unique device IDs.")

    def to_mapping(self) -> dict[str, object]:
        return {
            "sub_agent": self.sub_agent,
            "goal": self.goal,
            "inputs": dict(self.inputs),
            "grants": tuple(grant.to_mapping() for grant in self.grants),
        }


@dataclass(frozen=True)
class FinishPayload:
    """Proposal payload for terminal completion or agent-declared failure."""

    status: Literal["succeeded", "failed"] = "succeeded"
    result: Mapping[str, object] = field(default_factory=dict)
    reason: str | None = None
    error: StructuredError | None = None

    def __post_init__(self) -> None:
        if self.status not in ("succeeded", "failed"):
            raise ValueError(f"Unsupported FinishPayload.status: {self.status}")
        if self.status == "succeeded":
            if self.reason is not None:
                raise ValueError("FinishPayload(status='succeeded') cannot include reason.")
            if self.error is not None:
                raise ValueError("FinishPayload(status='succeeded') cannot include error.")
        if self.status == "failed" and self.reason is None and self.error is None:
            raise ValueError("FinishPayload(status='failed') requires reason or error.")
        if self.reason is not None:
            _require_non_empty(self.reason, "FinishPayload.reason")
        _assert_json_mapping(self.result, "FinishPayload.result")

    def to_mapping(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "status": self.status,
            "result": dict(self.result),
        }
        if self.reason is not None:
            payload["reason"] = self.reason
        if self.error is not None:
            encoded_error = to_json_value(self.error)
            if isinstance(encoded_error, dict):
                payload["error"] = encoded_error
        return payload


@dataclass(frozen=True)
class OperationControlPayload:
    """Control only a stable Action exposed by the owning Run."""

    target_action_id: str

    def __post_init__(self) -> None:
        _require_non_empty(self.target_action_id, "OperationControlPayload.target_action_id")

    def to_mapping(self) -> dict[str, object]:
        """Return the strict public control target."""
        return {"target_action_id": self.target_action_id}


@dataclass(frozen=True)
class WaitPayload:
    """A scheduling proposal may declare missing inputs on the direct Run edge."""

    waiting_for: tuple[WaitRequirement, ...] = ()

    def __post_init__(self) -> None:
        if len(self.waiting_for) > 16 or len(set(self.waiting_for)) != len(self.waiting_for):
            raise ValueError("Wait requirements must be unique and bounded to 16.")
        if any(not isinstance(item, WaitRequirement) for item in self.waiting_for):
            raise TypeError("Wait requires typed WaitRequirement entries.")

    def to_mapping(self) -> dict[str, object]:
        """Omit absent requirements on ordinary waits."""
        return {"waiting_for": to_json_value(self.waiting_for)} if self.waiting_for else {}


DecisionPayload = (
    ToolCallPayload
    | DeviceActionPayload
    | SelectEntityPayload
    | AskHumanPayload
    | DelegatePayload
    | FinishPayload
    | SignalPayload
    | WaitPayload
    | OperationControlPayload
)

_PayloadT = TypeVar("_PayloadT", bound=DecisionPayloadProtocol)


def payload_from_mapping(kind: str, value: Mapping[str, object]) -> DecisionPayload:
    """Normalize a JSON-safe mapping into the typed payload for one decision kind."""

    if kind in {"query_operation", "cancel_operation"}:
        if set(value) != {"target_action_id"}:
            raise ValueError("Operation control requires only target_action_id.")
        target = value["target_action_id"]
        if not isinstance(target, str):
            raise TypeError("Operation control target_action_id must be a string.")
        return OperationControlPayload(target)
    if kind == "wait":
        if set(value) - {"waiting_for"}:
            raise ValueError("AgentDecision(wait) payload contains unknown fields.")
        from lagrange_os.common.serialization import from_json_dict

        return from_json_dict(value, WaitPayload)
    if kind == "signal":
        from lagrange_os.common.serialization import from_json_dict

        return from_json_dict(value, SignalPayload)
    if kind == "tool_call":
        _assert_allowed_fields(value, kind, {"tool_name", "arguments"})
        return ToolCallPayload(
            tool_name=_required_string(value, "tool_name", kind),
            arguments=_mapping(_required(value, "arguments", kind), "arguments"),
        )
    if kind == "device_action":
        return _device_action_payload(value)
    if kind == "select_entity":
        _assert_allowed_fields(value, kind, {"device_id"})
        return SelectEntityPayload(device_id=_required_string(value, "device_id", kind))
    if kind == "delegate":
        _assert_allowed_fields(value, kind, {"sub_agent", "goal", "inputs", "grants"})
        raw_grants = value.get("grants", ())
        if not isinstance(raw_grants, tuple | list):
            raise TypeError("AgentDecision(delegate).grants must be a sequence.")
        return DelegatePayload(
            sub_agent=_required_string(value, "sub_agent", kind),
            goal=_required_string(value, "goal", kind),
            inputs=_mapping(_required(value, "inputs", kind), "inputs"),
            grants=tuple(_grant_from_mapping(grant, kind) for grant in raw_grants),
        )
    if kind == "ask_human":
        _assert_allowed_fields(value, kind, {"question", "options"})
        options = _required(value, "options", kind)
        if not isinstance(options, tuple | list):
            raise TypeError("AgentDecision(ask_human).options must be a sequence.")
        return AskHumanPayload(
            question=_required_string(value, "question", kind),
            options=tuple(_require_string(option, f"{kind}.options[]") for option in options),
        )
    if kind == "finish":
        _assert_allowed_fields(value, kind, {"status", "result", "reason", "error"})
        return _finish_payload(value)
    raise ValueError(f"Unsupported AgentDecision.kind: {kind}")


def _device_action_payload(value: Mapping[str, object]) -> DeviceActionPayload:
    """Validate proposal metadata separately from parameters sent to the device."""
    kind = "device_action"
    _assert_allowed_fields(
        value,
        kind,
        {
            "capability",
            "device_id",
            "params",
            "constraints",
            "effect_question",
            "failure_response",
            "recovery_of",
            "approval_deadline_at",
            "recovery_cause",
        },
    )
    response = None
    if "failure_response" in value:
        spec = _mapping(value["failure_response"], "failure_response")
        _assert_allowed_fields(spec, kind, {"signal", "capability"})
        response = DeviceFailureResponse(
            _required_string(spec, "signal", kind), _required_string(spec, "capability", kind)
        )
    return DeviceActionPayload(
        failure_response=response,
        recovery_of=cast(str | None, value.get("recovery_of")),
        approval_deadline_at=cast(str | None, value.get("approval_deadline_at")),
        recovery_cause=(
            from_json_dict(_mapping(value["recovery_cause"], "recovery_cause"), StructuredError)
            if "recovery_cause" in value
            else None
        ),
        capability=_required_string(value, "capability", kind),
        device_id=_required_string(value, "device_id", kind),
        params=_mapping(_required(value, "params", kind), "params"),
        constraints=_mapping(value.get("constraints", {}), "constraints"),
        effect_question=cast(str | None, value.get("effect_question")),
    )


def _finish_payload(value: Mapping[str, object]) -> FinishPayload:
    """Hydrate the explicit success/failure payload and its optional structured error."""
    kind = "finish"
    error = value.get("error")
    structured_error = (
        StructuredError(
            code=str(_required(error, "code", kind)),
            message=str(_required(error, "message", kind)),
            retryable=(
                bool(error.get("retryable", False)) if isinstance(error, Mapping) else False
            ),
            recovery_hint=(
                str(error["recovery_hint"])
                if isinstance(error, Mapping) and error.get("recovery_hint") is not None
                else None
            ),
            source=(
                str(error["source"])
                if isinstance(error, Mapping) and error.get("source") is not None
                else None
            ),
            details=(
                _mapping(error.get("details", {}), "error.details")
                if isinstance(error, Mapping)
                else {}
            ),
        )
        if isinstance(error, Mapping)
        else None
    )
    return FinishPayload(
        status=cast(Literal["succeeded", "failed"], str(value.get("status", "succeeded"))),
        result=_mapping(value.get("result", {}), "result"),
        reason=str(value["reason"]) if value.get("reason") is not None else None,
        error=structured_error,
    )


def payload_to_mapping(payload: DecisionPayload) -> dict[str, object]:
    """Return a JSON-safe mapping projection for a typed decision payload."""

    return payload.to_mapping()


def _grant_from_mapping(value: object, kind: str) -> DeviceCapabilityGrant:
    if not isinstance(value, Mapping):
        raise TypeError("AgentDecision(delegate).grants entries must be mappings.")
    _assert_allowed_fields(value, kind, {"device_id", "capabilities"})
    capabilities = _required(value, "capabilities", kind)
    if not isinstance(capabilities, tuple | list):
        raise TypeError("DeviceCapabilityGrant.capabilities must be a sequence.")
    return DeviceCapabilityGrant(
        device_id=_required_string(value, "device_id", kind),
        capabilities=tuple(
            _require_string(item, f"{kind}.grants[].capabilities[]") for item in capabilities
        ),
    )


def _required(value: Mapping[str, object], field_name: str, kind: str) -> object:
    if field_name not in value:
        raise ValueError(f"AgentDecision({kind}) requires payload fields: {field_name}.")
    return value[field_name]


def _required_string(value: Mapping[str, object], field_name: str, kind: str) -> str:
    """Require a string field without coercing malformed contract input."""
    return _require_string(
        _required(value, field_name, kind), f"AgentDecision({kind}).{field_name}"
    )


def _require_string(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    return value


def _assert_allowed_fields(value: Mapping[str, object], kind: str, allowed: set[str]) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(
            f"AgentDecision({kind}) payload contains unknown fields: {sorted(unknown)}"
        )


def _mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"AgentDecision payload field {field_name} must be a mapping.")
    _assert_json_mapping(value, f"AgentDecision.payload.{field_name}")
    return dict(value)


def _assert_json_mapping(value: Mapping[str, object], field_name: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping.")
    assert_json_safe(value)


def _require_non_empty(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")
