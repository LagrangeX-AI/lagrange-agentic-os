"""Settle affected branches before asking the sole Control owner to resume planning."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lagrange_os.common.payloads import runtime_error
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES
from lagrange_os.runtime.anomalies.routes import (
    affected_branch_run_ids,
    affected_operation_bindings,
)
from lagrange_os.runtime.recovery.fences import prepare_physical_guard
from lagrange_os.runtime.recovery.scope import RecoveryEvidence

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def terminalize_affected_branches(runtime: AgentRuntime, evidence: RecoveryEvidence) -> bool:
    """Request original branch endings; return true only after their tree facts are terminal."""
    from lagrange_os.runtime.runs.cancellation import terminalize_recovery_branch

    parents = {item.header.run_id: item.header.parent_run_id for item in evidence.facts}
    facts = {item.header.run_id: item for item in evidence.facts}
    sources = set(affected_branch_run_ids(evidence.facts))
    sources.update(
        record.ref.run_id
        for record in evidence.records
        if record.ref.device_id is not None and record.ref.status == "unknown"
    )
    sources.update(run_id for run_id, _, _, _ in affected_operation_bindings(evidence.facts))
    branches = set()
    for source in sources:
        current = source
        while (parent := parents[current]) is not None and parent != evidence.root_run_id:
            current = parent
        if current != evidence.root_run_id:
            branches.add(current)
    guard = prepare_physical_guard(
        runtime,
        evidence.source_revisions,
        evidence.runtime_revision,
        retired_revisions=evidence.retired_revisions,
    )
    if not guard(
        lambda: runtime._control.incoming.contain_original_branches(
            evidence.root_run_id,
            tuple(sorted(branches - evidence.retired_run_ids)),
            generation=evidence.generation,
            source_revisions=evidence.source_revisions,
        )
    ):
        return False
    from lagrange_os.runtime.operations.cancellation import request_stop

    request_stop(
        runtime,
        evidence.root_run_id,
        reason="Original affected branches remain interrupted.",
        recovery_generation=evidence.generation,
    )
    settled = True
    for branch in sorted(branches):
        members = {key for key in parents if _within(parents, key, branch)}
        if any(facts[key].header.status not in TERMINAL_RUN_STATUSES for key in members):
            settled = False
        if facts[branch].header.status in TERMINAL_RUN_STATUSES:
            continue
        terminalize_recovery_branch(
            runtime,
            branch,
            generation=evidence.generation,
            source_revision=facts[branch].revision,
            error=runtime_error(
                "runtime.recovery.branch_interrupted",
                "The affected branch was interrupted by recovery containment.",
            ),
        )
    return settled


def _within(parents: dict[str, str | None], run_id: str, branch: str) -> bool:
    current: str | None = run_id
    while current is not None:
        if current == branch:
            return True
        current = parents[current]
    return False
