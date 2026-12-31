"""Exact detached exports; no later reads can replace the captured committed version."""

from dataclasses import replace

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import deep_copy_contract_value
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    operation_requires_settlement,
)
from lagrange_os.harness.recovery.contracts import ExecutionRestriction, RecoveryContext
from lagrange_os.harness.session.facts import RunFactChanges
from lagrange_os.harness.session.state_port import RunStateSnapshot
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control import ControlSnapshot


class SnapshotExportError(RuntimeContractError):
    """The committed version remains known even when exporting its detached frame fails."""

    def __init__(self, committed_revision: int) -> None:
        super().__init__(
            "runtime.state.snapshot_export_failed", "Committed Run snapshot export failed."
        )
        self.committed_revision = committed_revision
        self.error = StructuredError(
            code=self.code, message=str(self), details={"committed_revision": committed_revision}
        )


class StateCapture:
    """Keep one detached exact-version frame; retries never consult current storage."""

    def __init__(self, snapshot: RunStateSnapshot) -> None:
        """Take ownership of the detached storage export or the private candidate below."""
        self._snapshot = snapshot

    @classmethod
    def after_changes(
        cls,
        before: RunStateSnapshot,
        changes: RunFactChanges,
        revision: int,
        *,
        control: ControlSnapshot,
    ) -> "StateCapture":
        """Prepare a candidate export before CAS; publish it only after confirmation."""
        # The storage export is exclusive to this frame. Changed facts can also
        # appear in the caller's mutation receipt, so detach those replacements.
        changes = deep_copy_contract_value(changes)
        operations = {
            record.ref.operation_id: record
            for record in (
                *before.state.pending_operation_records,
                *before.state.terminal_operation_records,
            )
        }
        operations.update((record.ref.operation_id, record) for record in changes.operations)
        groups = {group.group_id: group for group in before.state.decision_groups}
        groups.update((group.group_id, group) for group in changes.groups)
        proposals = {record.iteration_id: record for record in before.state.proposal_records}
        proposals.update((record.iteration_id, record) for record in changes.proposals)
        state = replace(
            changes.header.export() if changes.header is not None else before.state,
            pending_operation_records=tuple(
                record for record in operations.values() if record.ref.status == "pending"
            ),
            terminal_operation_records=tuple(
                record for record in operations.values() if record.ref.status != "pending"
            ),
            decision_groups=tuple(groups.values()),
            proposal_records=tuple(proposals.values()),
            effective_execution_deadline_at=before.state.effective_execution_deadline_at,
            recovery_context=None,
        )
        result = changes.result if changes.result_changed else before.result
        return cls(with_recovery_context(RunStateSnapshot(state, result, revision), control))

    def materialize(self) -> RunStateSnapshot:
        """Detach this exact frame; export failure must never replay the original commit."""
        try:
            return deep_copy_contract_value(self._snapshot)
        except Exception as exc:
            raise SnapshotExportError(self._snapshot.state_revision) from exc


def with_recovery_context(snapshot: RunStateSnapshot, control: ControlSnapshot) -> RunStateSnapshot:
    """Derive an export-only input from this exact fact frame and sampled local containment."""
    state = snapshot.state
    context = recovery_context_from_facts(
        control.run_id,
        state.recovery_anomalies,
        (*state.pending_operation_records, *state.terminal_operation_records),
        recovery_blocked=control.recovery_blocked,
        fenced_device_ids=control.fenced_device_ids,
    )
    return replace(snapshot, state=replace(state, recovery_context=context))


def recovery_context_from_facts(
    run_id: str,
    reports: tuple[AnomalyReport, ...],
    records: tuple[OperationRecord, ...],
    *,
    recovery_blocked: bool,
    fenced_device_ids: tuple[str, ...],
    affected_identities: tuple[tuple[str, str], ...] = (),
) -> RecoveryContext | None:
    """Derive causes and requested-scope restrictions from detached exact-version evidence."""
    devices = fenced_device_ids
    if not reports and not recovery_blocked and not devices:
        return None
    identities = {(report.run_id or run_id, report.operation_id) for report in reports}
    identities.update(affected_identities)
    restrictions: tuple[ExecutionRestriction, ...] = (
        (
            ExecutionRestriction(
                "recovery_gate",
                "run",
                run_id,
                "Execution is contained while physical stopping is verified.",
                "Required stops verified and affected branches settled.",
            ),
        )
        if recovery_blocked
        else ()
    )
    restrictions += tuple(
        ExecutionRestriction(
            "device_fence",
            "device",
            device_id,
            "Device remains isolated by its safety owner.",
            "Anomaly reasons closed, authoritative effects and stops confirmed.",
        )
        for device_id in devices
    )
    return RecoveryContext(
        reports,
        tuple(
            record
            for record in records
            if (record.ref.run_id, record.ref.operation_id) in identities
            or record.ref.device_id in devices
            and (record.ref.status == "pending" or operation_requires_settlement(record))
        ),
        devices,
        restrictions,
    )
