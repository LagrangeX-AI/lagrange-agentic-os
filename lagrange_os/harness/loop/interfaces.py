"""Agent loop interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Protocol, runtime_checkable

from lagrange_os.common.serialization import UNSET, Unset
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.loop.plan import RunPlan
from lagrange_os.harness.loop.planner_call import PlannerCall as PlannerCall
from lagrange_os.harness.loop.planner_call import current_planner_call as current_planner_call
from lagrange_os.harness.loop.proposal import ProposalRecord


@dataclass(frozen=True)
class AgentLoopProposal:
    """Proposal returned by AgentLoop for the current Harness iteration."""

    decisions: tuple[AgentDecision, ...]
    wake_after_s: float | None = field(default=None, kw_only=True)
    plan: RunPlan | None | Unset = field(default=UNSET, metadata={"omit_unset": True})
    applied_input_ids: tuple[str, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.applied_input_ids, tuple)
            or len(self.applied_input_ids) > 256
            or any(
                not isinstance(key, str) or not key or len(key) > 256
                for key in self.applied_input_ids
            )
            or len(set(self.applied_input_ids)) != len(self.applied_input_ids)
        ):
            raise ValueError("Applied inputs must name distinct bounded inbox IDs.")
        if self.wake_after_s is not None and (
            isinstance(self.wake_after_s, bool)
            or not isfinite(self.wake_after_s)
            or self.wake_after_s <= 0
        ):
            raise ValueError("wake_after_s must be finite and positive.")
        if self.wake_after_s is not None and any(d.kind == "finish" for d in self.decisions):
            raise ValueError("finish cannot schedule a future wake.")
        if (
            any(d.kind in {"query_operation", "cancel_operation"} for d in self.decisions)
            and len(self.decisions) != 1
        ):
            raise ValueError("Operation control must be a singleton proposal.")
        if any(d.kind == "signal" for d in self.decisions) and len(self.decisions) != 1:
            raise ValueError("Signal must be the sole decision.")
        if not self.decisions:
            raise ValueError("AgentLoopProposal.decisions must be non-empty.")
        if self.plan is not UNSET and self.plan is not None and not isinstance(self.plan, RunPlan):
            raise TypeError("AgentLoopProposal.plan must be RunPlan, null, or omitted.")
        if any(decision.kind == "wait" for decision in self.decisions) and len(self.decisions) != 1:
            raise ValueError("AgentLoopProposal wait must be the sole decision.")
        for decision in self.decisions:
            if not isinstance(decision, AgentDecision):
                raise TypeError("AgentLoopProposal.decisions must contain AgentDecision values.")


@runtime_checkable
class ProposalFeedbackListener(Protocol):
    """Optional loop callback, serialized with next; receipt loss may repeat a disposition."""

    def on_proposal_feedback(self, record: ProposalRecord) -> None: ...


@runtime_checkable
class AgentLoop(Protocol):
    """Planner loop interface that proposes the next governed decision.

    AgentLoop may wrap LangChain, LangGraph, a rule policy, or a custom planner.
    The full run loop is owned by the Harness kernel; each call to next()
    returns one or more next-step proposals, not permission to execute side effects.
    """

    def next(self, context: AgentContext) -> AgentLoopProposal:
        """Return the next proposal for the current Harness iteration."""
        ...
