"""Bind read-only proposal feedback to one Run state owner."""

from lagrange_os.common.time import now_iso
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.session.facts import AcknowledgeInputs, RunChanges
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunResult
from lagrange_os.harness.session.state_port import RunStatePort


class ScopedProposalFeedbackReader:
    """Expose isolated committed records without accepting caller-supplied identity."""

    def __init__(self, state_port: RunStatePort, run_id: str) -> None:
        self._state_port = state_port
        self._run_id = run_id

    def acknowledge_inputs(self, message_ids: tuple[str, ...]) -> None:
        """Confirm the receiver's durably applied input identities idempotently."""
        if message_ids:
            self._state_port.apply(
                self._run_id, RunChanges((AcknowledgeInputs(message_ids),), now_iso())
            )

    def read_result(self) -> RunResult | None:
        """Read the bound Run's terminal record, including during resource cleanup."""
        try:
            result = self._state_port.load_result(self._run_id)
            return result if result is not None and result.status in TERMINAL_RUN_STATUSES else None
        except KeyError:
            return None

    def list_records(self) -> tuple[ProposalRecord, ...]:
        """Read the canonical snapshot; an unpublished Run has no records yet."""
        try:
            return self._state_port.read_proposals(self._run_id)
        except KeyError:
            return ()
