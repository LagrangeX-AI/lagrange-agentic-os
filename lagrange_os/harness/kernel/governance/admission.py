"""Structural admission rules for Harness decision groups."""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping, cast

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.evidence_limits import MAX_EXECUTION_REQUEST_BYTES, evidence_size
from lagrange_os.common.payloads import runtime_error
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.governance.guardrails import (
    GuardrailEscalationRequest,
    GuardrailReviewResult,
)
from lagrange_os.harness.kernel.execution.device_admission import (
    capability_profile_error,
    capability_view_for,
    device_approval_required,
    device_entity_gating_error,
)
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.loop.payloads import (
    DelegatePayload,
    DeviceActionPayload,
    OperationControlPayload,
    ToolCallPayload,
)
from lagrange_os.harness.session.decision_groups import decision_action_id

_SINGLETON_DECISION_KINDS = ("ask_human", "finish", "query_operation", "cancel_operation")


def is_short_query(decisions: tuple[AgentDecision, ...], context: AgentContext) -> bool:
    """Only trusted synchronous read-only Tools may consume the reserved capacity."""
    names = {tool.name for tool in context.read_only_tools if tool.result_mode == "sync"}
    return bool(decisions) and all(
        decision.kind == "tool_call"
        and decision.require_payload(ToolCallPayload).tool_name in names
        for decision in decisions
    )


def constrain_decision(
    decision: AgentDecision,
    constraints: Mapping[str, object],
) -> AgentDecision:
    """Apply JSON-safe policy constraints to the next execution request."""

    payload = decision.payload_mapping()
    allowed_fields = {
        "tool_call": {"timeout_s", "arguments"},
        "device_action": {
            "timeout_s",
            "params",
            "constraints",
            "capability",
            "device_id",
        },
    }.get(decision.kind, set())
    unsupported = set(constraints) - allowed_fields
    if unsupported:
        raise ValueError(
            f"Unsupported guardrail constraint field: {next(iter(sorted(unsupported)))}"
        )
    timeout_s = _constrained_timeout(decision.timeout_s, constraints.get("timeout_s"))
    for field_name in ("arguments", "params", "constraints"):
        _merge_mapping_constraint(payload, constraints, field_name)
    for field_name in ("capability", "device_id"):
        if field_name in constraints and constraints[field_name] != payload.get(field_name):
            raise ValueError("Guardrail constraints cannot change the admitted target.")
    if evidence_size({"parameters": payload, "timeout_s": timeout_s}) > MAX_EXECUTION_REQUEST_BYTES:
        raise ValueError("Governed request exceeds its execution evidence budget.")
    return replace(decision, payload=payload, timeout_s=timeout_s)


def validate_decision_group_admission(
    decisions: object,
    context: AgentContext,
) -> StructuredError | None:
    """Return an admission error for an invalid AgentLoop proposal."""

    error = _validate_decision_container(decisions, context)
    if error is not None:
        return error
    admitted = cast(tuple[AgentDecision, ...], decisions)
    for decision in admitted:
        if decision.kind == "device_action":
            payload = decision.require_payload(DeviceActionPayload)
            error = device_entity_gating_error(
                context=context, device_id=payload.device_id, capability=payload.capability
            )
            if error is not None:
                return error
        if decision.kind not in {"query_operation", "cancel_operation"}:
            continue
        target = decision.require_payload(OperationControlPayload).target_action_id
        if not context.has_operation_control_target(target):
            return runtime_error(
                "operation.control.target_unavailable",
                "Control target is not a visible responsibility owned by this Run.",
            )
    error = _validate_decision_kinds(admitted, context)
    if error is not None:
        return error
    return _validate_group_concurrency(admitted, context)


def static_admission_result(
    *,
    decision: AgentDecision,
    context: AgentContext,
    group_id: str,
    decision_index: int,
    has_human_task_provider: bool,
    skip_simulation_risk_approval: bool = False,
) -> GuardrailReviewResult | None:
    """Return the built-in real-device approval decision when required.

    The request identity is derived from the reviewed action, not from the Run
    and capability alone: two decisions calling one capability are separate
    approval instances and must not share an identity that is also used as the
    HumanTask idempotency key. Reviewing the same action again keeps it stable.
    """

    if decision.kind != "device_action":
        return None
    payload = decision.require_payload(DeviceActionPayload)
    profile_error = capability_profile_error(context, payload.device_id, payload.capability)
    if profile_error is not None:
        return GuardrailReviewResult(
            decision="deny",
            policy_id="harness.static_admission",
            reason=profile_error.message,
            error=profile_error,
        )
    capability_view = capability_view_for(context, payload.device_id, payload.capability)
    if not payload.recovery_of and not device_approval_required(
        context,
        payload.device_id,
        payload.capability,
        has_human_task_provider=has_human_task_provider,
        skip_simulation_risk_approval=skip_simulation_risk_approval,
    ):
        return None
    real_approval = _requires_real_device_approval(decision=decision, context=context)
    return GuardrailReviewResult(
        decision="escalate",
        policy_id="harness.static_admission",
        reason="Device capability requires approval before execution.",
        escalation_request=GuardrailEscalationRequest(
            request_id=f"{decision_action_id(group_id, decision_index)}:approval",
            kind="approval",
            payload={
                "device_id": payload.device_id,
                "capability": payload.capability,
                "execution_mode": context.execution_mode,
                "require_real_device_approval": real_approval,
                "risk_level": capability_view.risk_level if capability_view is not None else None,
                "requires_approval": (
                    capability_view.requires_approval if capability_view is not None else False
                ),
            },
        ),
    )


def _validate_decision_container(
    decisions: object,
    context: AgentContext,
) -> StructuredError | None:
    if not isinstance(decisions, tuple):
        return runtime_error(
            "decision_group.invalid",
            "AgentLoopProposal.decisions must be a tuple of AgentDecision values.",
        )
    if not decisions:
        return runtime_error(
            "decision_group.empty",
            "AgentLoopProposal must contain at least one AgentDecision.",
        )
    if not all(isinstance(decision, AgentDecision) for decision in decisions):
        return runtime_error(
            "decision_group.invalid_child",
            "Decision group children must be AgentDecision values.",
        )
    if len(decisions) > context.decision_constraints.max_decisions_per_step:
        return runtime_error(
            "decision_group.too_many",
            "AgentLoopProposal contains too many AgentDecision values.",
        )
    return None


def _validate_decision_kinds(
    decisions: tuple[AgentDecision, ...],
    context: AgentContext,
) -> StructuredError | None:
    kinds = tuple(decision.kind for decision in decisions)
    if "select_entity" not in kinds:
        return _validate_delegate_group(decisions, kinds)
    if "select_entity" not in context.decision_constraints.allowed_kinds:
        return runtime_error(
            "decision_group.kind_not_allowed",
            "select_entity is not allowed in the current run scope.",
        )
    if any(kind != "select_entity" for kind in kinds):
        return runtime_error(
            "entity_selection.group_mixed",
            "select_entity cannot share a DecisionGroup with other kinds.",
        )
    device_ids = tuple(str(decision.payload_mapping()["device_id"]) for decision in decisions)
    if len(set(device_ids)) != len(device_ids):
        return runtime_error(
            "entity_selection.device_duplicate",
            "A selection group cannot select the same device more than once.",
        )
    if context.world_state is None:
        return runtime_error(
            "world_state.context.unavailable",
            "Device selection requires a trusted WorldState snapshot.",
        )
    selectable = {device.device_id for device in context.available_devices} | {
        device.device_id for device in context.run_devices
    }
    unknown = next(
        (device_id for device_id in device_ids if device_id not in selectable),
        None,
    )
    if unknown is not None:
        return runtime_error(
            "entity_selection.candidate_unknown",
            f"Device is not selectable in the current context: {unknown}",
        )
    return None


def _validate_delegate_group(
    decisions: tuple[AgentDecision, ...],
    kinds: tuple[str, ...],
) -> StructuredError | None:
    if "delegate" not in kinds:
        return None
    if any(kind != "delegate" for kind in kinds):
        return StructuredError(
            code="delegate.group.mixed_decision",
            message="delegate cannot share a DecisionGroup with other kinds.",
            source="harness.kernel",
            details={"decision_kinds": kinds},
        )
    seen_device_ids: set[str] = set()
    for decision in decisions:
        for grant in decision.require_payload(DelegatePayload).grants:
            if grant.device_id in seen_device_ids:
                return StructuredError(
                    code="delegate.grant.device_shared",
                    message="Sibling delegates cannot share the same device.",
                    source="harness.kernel",
                    details={"device_id": grant.device_id},
                )
            seen_device_ids.add(grant.device_id)
    return None


def _validate_group_concurrency(
    decisions: tuple[AgentDecision, ...],
    context: AgentContext,
) -> StructuredError | None:
    if len(decisions) == 1:
        return None
    constraints = context.decision_constraints
    if not constraints.concurrency_enabled:
        return runtime_error(
            "decision_group.concurrency_disabled",
            "RuntimeProfile does not allow concurrent AgentDecision values.",
        )
    kinds = tuple(decision.kind for decision in decisions)
    if any(kind in _SINGLETON_DECISION_KINDS for kind in kinds):
        return runtime_error(
            "decision_group.singleton_mixed",
            "ask_human and finish must be returned as singleton AgentDecision values.",
        )
    allowed = set(constraints.allowed_kinds)
    disallowed = tuple(kind for kind in kinds if kind not in allowed)
    if disallowed:
        return runtime_error(
            "decision_group.kind_not_allowed",
            f"Concurrent AgentDecision kind is not allowed: {disallowed[0]}",
        )
    return None


def _requires_real_device_approval(
    *,
    decision: AgentDecision,
    context: AgentContext,
) -> bool:
    return (
        context.execution_mode == "real_run"
        and decision.kind == "device_action"
        and context.decision_constraints.require_real_device_approval
    )


def _merge_mapping_constraint(
    payload: dict[str, object],
    constraints: Mapping[str, object],
    field_name: str,
) -> None:
    value = constraints.get(field_name)
    if value is None:
        return
    if not isinstance(value, Mapping):
        payload[field_name] = value
        return
    existing = payload.get(field_name, {})
    payload[field_name] = (
        {**dict(existing), **dict(value)} if isinstance(existing, Mapping) else dict(value)
    )


def _constrained_timeout(
    current: float | None,
    constrained: object,
) -> float | None:
    if constrained is None:
        return current
    if not isinstance(constrained, int | float | str):
        raise TypeError("GuardrailReviewResult.constraints['timeout_s'] must be numeric.")
    constrained_timeout = float(constrained)
    if constrained_timeout <= 0:
        raise ValueError("GuardrailReviewResult.constraints['timeout_s'] must be greater than 0.")
    return constrained_timeout if current is None else min(current, constrained_timeout)


__all__ = [
    "constrain_decision",
    "static_admission_result",
    "validate_decision_group_admission",
]
