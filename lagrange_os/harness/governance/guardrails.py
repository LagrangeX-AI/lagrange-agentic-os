"""Guardrail policy contracts and interface."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal, Mapping, Protocol, runtime_checkable

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import assert_json_safe
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.loop.decision import AgentDecision

GuardrailDecision = Literal["allow", "deny", "escalate", "constrain"]

_GUARDRAIL_DECISIONS = {"allow", "deny", "escalate", "constrain"}


@dataclass(frozen=True)
class GuardrailReviewRequest:
    """Execution-admission review request for one proposed AgentDecision.

    The request is intentionally scoped to the current Harness guardrail gate.
    It does not model tool requests, capability execution requests, or operation
    lifecycle facts; those belong to execution and recovery stages.
    """

    run_id: str
    agent_context: AgentContext
    decision: AgentDecision
    correlation_id: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.run_id, "GuardrailReviewRequest.run_id")
        _validate_optional_non_empty(self.correlation_id, "correlation_id")


@dataclass(frozen=True)
class GuardrailEscalationRequest:
    """Minimal blocking escalation identity and handler payload from a policy."""

    request_id: str
    kind: str
    payload: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty(self.request_id, "GuardrailEscalationRequest.request_id")
        _require_non_empty(self.kind, "GuardrailEscalationRequest.kind")
        assert_json_safe(self.payload)


@dataclass(frozen=True)
class GuardrailEscalationRef:
    """Stable identity for one blocking Guardrail escalation operation."""

    operation_id: str
    escalation_kind: str
    decision_index: int
    policy_id: str
    request_id: str
    reviewed_decision: AgentDecision

    def __post_init__(self) -> None:
        _require_non_empty(self.operation_id, "GuardrailEscalationRef.operation_id")
        _require_non_empty(
            self.escalation_kind,
            "GuardrailEscalationRef.escalation_kind",
        )
        if self.decision_index < 0:
            raise ValueError("GuardrailEscalationRef.decision_index must be non-negative.")
        _require_non_empty(self.policy_id, "GuardrailEscalationRef.policy_id")
        _require_non_empty(self.request_id, "GuardrailEscalationRef.request_id")
        if not isinstance(self.reviewed_decision, AgentDecision):
            raise TypeError("GuardrailEscalationRef.reviewed_decision must be AgentDecision.")

    def covers_decision(self, decision: AgentDecision) -> bool:
        """Accept only the reviewed action or the same action with a shorter timeout."""
        reviewed = self.reviewed_decision
        if replace(decision, timeout_s=reviewed.timeout_s) != reviewed:
            return False
        return reviewed.timeout_s is None or (
            decision.timeout_s is not None and decision.timeout_s <= reviewed.timeout_s
        )

    def matches(
        self,
        *,
        decision_index: int,
        policy_id: str,
        request_id: str,
        escalation_kind: str,
    ) -> bool:
        """Return whether this ref identifies the same review-local escalation."""

        return (
            self.decision_index == decision_index
            and self.policy_id == policy_id
            and self.request_id == request_id
            and self.escalation_kind == escalation_kind
        )


@dataclass(frozen=True)
class GuardrailReviewResult:
    """Review decision returned by a GuardrailPolicy.

    ``decision="constrain"`` allows a policy to request a narrowed
    AgentDecision. GuardrailEngine applies ``constraints`` by creating a new
    AgentDecision for later policy reviews and execution; policies must not
    mutate the request decision in place. A trusted allow review can opt this
    simulation decision out of implicit risk approval. Explicit approval needs,
    other policies and all non-simulation checks remain in force.
    """

    decision: GuardrailDecision
    policy_id: str
    reason: str
    constraints: Mapping[str, object] = field(default_factory=dict)
    escalation_request: GuardrailEscalationRequest | None = None
    error: StructuredError | None = None
    skip_simulation_risk_approval: bool = False

    def __post_init__(self) -> None:
        _validate_guardrail_decision(self.decision)
        if type(self.skip_simulation_risk_approval) is not bool or (
            self.skip_simulation_risk_approval and self.decision != "allow"
        ):
            raise ValueError("Only an allow review may skip implicit simulation risk approval.")
        _require_non_empty(self.policy_id, "GuardrailReviewResult.policy_id")
        _require_non_empty(self.reason, "GuardrailReviewResult.reason")
        if self.escalation_request is not None and self.decision not in (
            "escalate",
            "constrain",
        ):
            raise ValueError(
                "GuardrailReviewResult.escalation_request is only valid for "
                "escalate or constrain decisions."
            )
        if self.decision == "deny" and self.error is None:
            raise ValueError("GuardrailReviewResult(decision='deny') requires StructuredError.")
        assert_json_safe(self.constraints)


@runtime_checkable
class GuardrailPolicy(Protocol):
    """Policy that can allow, deny, escalate, or constrain execution.

    ``review`` is side-effect free, but it is not a read-only check: returning
    ``GuardrailReviewResult(decision="constrain", ...)`` authorizes the
    GuardrailEngine to derive a constrained AgentDecision for subsequent policy
    reviews and execution.
    """

    def review(self, request: GuardrailReviewRequest) -> GuardrailReviewResult: ...


def _require_non_empty(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")


def _validate_optional_non_empty(value: str | None, field_name: str) -> None:
    if value is not None and not value.strip():
        raise ValueError(f"{field_name} must be non-empty when present.")


def _validate_guardrail_decision(value: str) -> None:
    if value not in _GUARDRAIL_DECISIONS:
        raise ValueError(f"Unsupported GuardrailReviewResult.decision: {value}")
