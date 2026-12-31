"""Failed construction retains the same original cleanup ownership as ordinary close."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lagrange_os.runtime.contracts.close_report import RuntimeCloseReport

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def resume_core_cleanup(runtime: AgentRuntime) -> RuntimeCloseReport:
    """Continue the original partial Runtime without creating a second cleanup registry."""
    from lagrange_os.runtime.runs.shutdown import close_runtime

    return close_runtime(runtime)
