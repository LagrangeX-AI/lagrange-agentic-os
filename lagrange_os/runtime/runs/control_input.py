"""Deliver already committed planning input through the sole progression owner."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES

if TYPE_CHECKING:
    from lagrange_os.harness.session.state_port import RunControlSnapshot
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def sync_control_input(
    runtime: AgentRuntime, run_id: str, confirmed: RunControlSnapshot | None = None
) -> None:
    """Notify the confirmed input version; its fact owner commits before this handoff.

    No caller holds a control lock. Notification remains in RuntimeControl if
    worker submission fails, and an existing owner atomically receives dirty input.
    """
    facts = confirmed if confirmed is not None else runtime._state_port.read_control(run_id)
    if facts.status in TERMINAL_RUN_STATUSES:
        return
    if runtime._control.notify(run_id, facts.planning_input_revision) is None:
        return
    local = runtime._control.snapshot(run_id)
    if not local.blocked and not local.closing:
        runtime._dispatcher.schedule(run_id)


def wake_surviving_runs(runtime: AgentRuntime, root_id: str) -> None:
    """Notify surviving siblings after the original recovery input was committed."""
    for run_id in runtime._control.run_ids():
        if run_id == root_id:
            continue
        local = runtime._control.find_snapshot(run_id)
        if (
            local is not None
            and local.root_run_id == root_id
            and not local.closing
            and local.terminal is None
        ):
            sync_control_input(runtime, run_id)
