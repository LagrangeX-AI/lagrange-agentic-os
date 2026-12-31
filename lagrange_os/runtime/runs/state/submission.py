"""Fixed in-flight submissions, not mutable canonical facts or executable transactions."""

from dataclasses import dataclass, field, replace
from typing import Literal

from lagrange_os.common.deadline import Deadline
from lagrange_os.harness.session.facts import RunFactChanges, RunFactSlice, RunReadSet
from lagrange_os.harness.session.run_state import is_guardrail_approval_operation
from lagrange_os.harness.session.state_port import RunEvidencePending, RunMutationResult
from lagrange_os.runtime.control import (
    AcceptanceTicket,
    TerminalTicket,
)
from lagrange_os.runtime.runs.state.capture import StateCapture
from lagrange_os.runtime.storage.contracts import DispatchIntent, StorageCommit


@dataclass(frozen=True)
class PreparedCommit:
    """One original candidate retained only until its storage outcome is definitive."""

    request: StorageCommit
    handoff: AcceptanceTicket | None
    mutation: RunMutationResult | None = None
    capture: StateCapture | None = None
    terminal: TerminalTicket | None = None
    retain_handoff: bool = False
    io_deadline: Deadline = field(kw_only=True)
    before_facts: RunFactSlice | None = None
    delta: RunFactChanges | None = None
    retry_on_conflict: bool = False
    release_handoff_on_retry: bool = False

    @property
    def approval_write(self) -> Literal["register", "retire"] | None:
        """Only registration and local retirement belong to an unclaimed approval."""
        if any(
            isinstance(item.payload, DispatchIntent)
            and item.payload.purpose == "guardrail_approval"
            for item in self.request.originals
        ):
            return "register"
        if self.delta is not None and any(
            record.settlement_basis == "local_not_dispatched"
            and is_guardrail_approval_operation(record.ref)
            for record in self.delta.operations
        ):
            return "retire"
        return None


class PendingApprovalCommit(RunEvidencePending):
    """Carry an inconclusive approval submission back to its original invocation."""

    def __init__(self, candidate: PreparedCommit) -> None:
        super().__init__("Original approval write awaits a confirmed receipt.")
        self.candidate = candidate


def merge_reads(left: RunReadSet, right: RunReadSet) -> RunReadSet:
    """Union finite identities without discarding an earlier same-version relation."""
    return replace(
        left,
        operation_ids=tuple(dict.fromkeys((*left.operation_ids, *right.operation_ids))),
        group_ids=tuple(dict.fromkeys((*left.group_ids, *right.group_ids))),
        proposal_ids=tuple(dict.fromkeys((*left.proposal_ids, *right.proposal_ids))),
        related_group_ids=tuple(dict.fromkeys((*left.related_group_ids, *right.related_group_ids))),
        include_latest_group=left.include_latest_group or right.include_latest_group,
        proposal_revisions=tuple(
            dict.fromkeys((*left.proposal_revisions, *right.proposal_revisions))
        ),
        responsibility_ids=tuple(
            dict.fromkeys((*left.responsibility_ids, *right.responsibility_ids))
        ),
    )
