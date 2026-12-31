"""Commit a frozen interval once and project every active Run's resulting soft deadline."""

from typing import TYPE_CHECKING

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.time import now_iso
from lagrange_os.harness.session.facts import CreditPausedBudget, RunChanges, RunFactSlice
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES
from lagrange_os.harness.session.state_port import RunRevisionConflict
from lagrange_os.runtime.runs.wake import project_deadlines

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def credit_frozen_budget(
    runtime: "AgentRuntime", root_id: str, *, budget_version: int, paused_budget_total_s: float
) -> None:
    """Persist only the Root scope, resolve unknown receipts, then rearm the active tree."""
    change = CreditPausedBudget(budget_version, paused_budget_total_s)
    root_facts = runtime._state_port._writer.call(
        root_id, lambda: _confirm_credit(runtime, root_id, change)
    )
    root_budget = root_facts.header.paused_budget_total_s, root_facts.header.budget_version
    for run_id in runtime._control.run_ids():
        local = runtime._control.find_snapshot(run_id)
        if local is None or local.root_run_id != root_id or local.closing or local.terminal:
            continue
        facts = root_facts if run_id == root_id else runtime._state_port.read_facts(run_id)
        if facts.header.status in TERMINAL_RUN_STATUSES:
            continue
        project_deadlines(runtime, facts, generation=local.generation, root_budget=root_budget)


def _confirm_credit(
    runtime: "AgentRuntime", root_id: str, change: CreditPausedBudget
) -> RunFactSlice:
    port = runtime._state_port
    deadline = Deadline(runtime._scene_profile.call_timeout_s)
    while True:
        facts = port.read_facts(root_id, deadline=deadline)
        header = facts.header
        if header.budget_version >= change.budget_version:
            if (
                header.budget_version == change.budget_version
                and header.paused_budget_total_s != change.paused_budget_total_s
            ):
                raise ValueError("A confirmed budget version must retain the original credit.")
            return facts
        try:
            resolved = port._apply(
                root_id,
                RunChanges((change,), now_iso()),
                expected_revision=facts.revision,
                capture=False,
                skip_noop=True,
                loaded_facts=facts,
            )
            if resolved.after_facts is not None:
                return resolved.after_facts
        except RunRevisionConflict:
            deadline.remaining()
