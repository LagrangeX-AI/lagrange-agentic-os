"""Narrow process-local checkpoint port for an original planning input or governed group."""

from typing import Protocol

from lagrange_os.extensions.hooks import HookStage
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.loop.decision import AgentDecision


class CheckpointGate(Protocol):
    """Recover original planning input and admit a planning or dispatch checkpoint."""

    def planning_context(
        self, run_id: str, root_id: str, iteration_id: str, generation: int, input_revision: int
    ) -> AgentContext | None:
        """Return a previously released planning input before performing external reads."""
        ...

    def checkpoint(
        self,
        stage: HookStage,
        context: AgentContext,
        generation: int,
        decisions: tuple[AgentDecision, ...],
    ) -> AgentContext:
        """Evaluate the immutable candidate before ordinary admission."""
        ...


class HookYield(Exception):
    """Release the progression worker while preserving the original admitted candidate."""
