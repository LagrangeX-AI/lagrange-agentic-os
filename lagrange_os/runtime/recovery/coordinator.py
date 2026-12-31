"""Event-driven recovery: finite evidence work, original responsibilities and exact release
fences.
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.common.time import format_iso, now, now_iso
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
)
from lagrange_os.harness.session.facts import RunChanges, SetMetadata
from lagrange_os.harness.session.state_port import (
    RunEvidencePending,
    RunRevisionConflict,
)
from lagrange_os.runtime.anomalies.index import AnomalyIngestOutcome
from lagrange_os.runtime.control.incoming import ControlBudget
from lagrange_os.runtime.control.work import WorkAdmissionSealed
from lagrange_os.runtime.recovery.approvals import blocking_records, retire_stale_approvals
from lagrange_os.runtime.recovery.context_input import refresh_recovery_inputs
from lagrange_os.runtime.recovery.execution import (
    normalize_retained_stops,
    observe_uncertain_records,
)
from lagrange_os.runtime.recovery.fences import (
    release_proven_device_fences,
    release_unbound_device_fences,
)
from lagrange_os.runtime.recovery.human_verification import (
    reconcile_human_verifications,
)
from lagrange_os.runtime.recovery.replanning import terminalize_affected_branches
from lagrange_os.runtime.recovery.scope import (
    RecoveryEvidence,
    owning_root_run_id,
    read_recovery_evidence,
)
from lagrange_os.runtime.storage import StorageError

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime

_LOGGER = get_structured_logger(__name__)


class RuntimeRecoveryCoordinator:
    """Reconcile canonical evidence through the Runtime's original control and work owners."""

    def __init__(self, runtime: AgentRuntime) -> None:
        self._runtime = runtime

    def ingest(self, outcome: AnomalyIngestOutcome) -> None:
        """Confirmed facts request work; admission already performed immediate local cutoff."""
        if outcome.result.report_status not in {"accepted", "duplicate"}:
            return
        self._runtime._work.submit(
            "delivery", outcome.result.run_id or self._runtime.runtime_instance_id
        )
        local = (
            self._runtime._control.find_snapshot(outcome.result.run_id)
            if outcome.result.run_id is not None
            else None
        )
        if local is not None and not local.recovery_blocked:
            from lagrange_os.runtime.runs.control_input import sync_control_input

            sync_control_input(self._runtime, local.run_id)
        runtime_id = self._runtime.runtime_instance_id
        original_scope = outcome.root_run_id or runtime_id
        self.submit(original_scope)
        devices = outcome.report.affected_device_ids
        if devices and original_scope != runtime_id:
            self.submit(runtime_id)
        if outcome.report.state == "closed":
            self.notify_device_fences(devices, already_notified=(original_scope, runtime_id))

    def notify_device_fences(
        self, device_ids: tuple[str, ...], *, already_notified: tuple[str, ...] = ()
    ) -> None:
        """Recheck affected device owners after an anomaly write or ingress guard exits."""
        runtime = self._runtime
        for scope in dict.fromkeys(
            lease.run_id or runtime.runtime_instance_id
            for device_id in device_ids
            if (lease := runtime._control.devices.device_snapshot(device_id)) is not None
            and "anomaly" in lease.fence_reasons
        ):
            if scope in already_notified:
                continue
            try:
                self.submit(scope)
            except BufferError:
                # Recovery capacity release rescans both Run-owned and unbound fences.
                continue
            except Exception as error:
                if isinstance(error, WorkAdmissionSealed) and runtime._control.is_closing:
                    continue
                _LOGGER.error(
                    "Anomaly fence recovery notification failed.",
                    extra=structured_log_extra(scope_id=scope, error_type=type(error).__name__),
                )

    def submit(self, run_id: str) -> None:
        """Coalesce original evidence work under its root owner, including ordinary returns."""
        root = owning_root_run_id(self._runtime, run_id)
        self._runtime._work.submit("recovery", root or run_id)

    def ensure_budget(self, scope_id: str) -> ControlBudget:
        """Reserve and project the original deadline without reading execution storage."""
        from lagrange_os.runtime.runs.wake import ensure_budget_deadline

        budget = self._budget(scope_id)
        ensure_budget_deadline(self._runtime, budget)
        return budget

    def needs_reconciliation(self, run_id: str) -> bool:
        """Read local unresolved facts and actual returns without calling storage or providers."""
        local = self._runtime._control.find_snapshot(run_id)
        if local is None:
            return False
        _, refresh_token = self._runtime._control.recovery_refresh_state(run_id)
        return (
            local.recovery_blocked
            or local.effect_answer_token is not None
            or refresh_token is not None
            or bool(self._runtime._control.calls.recorded_returns(run_id))
            or bool(local.fenced_device_ids or local.unflushed_local_guards)
            or any(
                (original.returned and original.request.operation_id is not None)
                or (original.sealed and not original.dispatched)
                for original in self._runtime._control.calls.invocations(run_id)
            )
        )

    def observe_operation_records(self, records: tuple[OperationRecord, ...]) -> None:
        """Apply containment to confirmed records whose execution evidence remains uncertain."""
        observe_uncertain_records(self._runtime, records)

    def operation_fact_changed(self, run_id: str, records: tuple[OperationRecord, ...]) -> None:
        """Apply local containment, then notify recovery only when the tree has recovery work."""
        self.observe_operation_records(records)
        root = owning_root_run_id(self._runtime, run_id)
        if root is None:
            return
        local = self._runtime._control.find_snapshot(root)
        if local is None:
            return
        activity, refresh_token = self._runtime._control.recovery_refresh_state(root)
        if (
            activity
            or local.effect_answer_token is not None
            or refresh_token is not None
            or local.recovery_blocked
            or local.fenced_device_ids
        ):
            self._runtime._control.mark_recovery_activity(root, require_refresh=True)
            self.submit(root)

    def retry(self, run_id: str) -> None:
        """Revisit original work on explicit input, within its existing retry budget."""
        self._runtime._control.abandoned.retry_resource_closes(run_id)
        self.submit(run_id)

    def advance(self, root_id: str) -> None:
        """Perform a finite step only for an ingress, source result, owner exit, or original
        deadline.
        """
        runtime = self._runtime
        try:
            if root_id == runtime.runtime_instance_id:
                from lagrange_os.runtime.runs.wake import ensure_budget_deadline

                ensure_budget_deadline(runtime, self._budget(root_id))
                if runtime._control.work.claim_recovery_storage():
                    release_unbound_device_fences(runtime)
                return
            if not runtime._control.work.claim_recovery_storage():
                return
            # Each original unresolved commit is queried once. Unknown returns
            # without retrying its payload or submitting another business ID.
            members = runtime._control.pending_reconciliation_members(root_id)
            from lagrange_os.runtime.operations.status_updates import settle_actual_invocations

            for member in members:
                # A Stop/result commit can precede this anomaly's acceptance.
                # Resolve that exact owner first; otherwise anomaly arbitration
                # would repeatedly stop at the same unrelated pending commit.
                settle_actual_invocations(runtime, member)
            # Settlement can change recovery state or race retirement of the whole tree.
            local = runtime._control.find_snapshot(root_id)
            if local is None:
                return
            if runtime._hooks is not None and local.recovery_blocked:
                runtime._hooks.reap(root_id)
            if not local.recovery_blocked:
                evidence = None
                if local.fenced_device_ids or local.effect_answer_token is not None:
                    evidence = read_recovery_evidence(runtime, root_id)
                    if reconcile_human_verifications(runtime, evidence):
                        evidence = None
                if local.effect_answer_token is not None:
                    runtime._control.calls.finish_effect_answers(root_id, local.effect_answer_token)
                had_fences = bool(local.fenced_device_ids)
                if had_fences:
                    release_proven_device_fences(
                        runtime, evidence or read_recovery_evidence(runtime, root_id)
                    )
                activity, refresh_token = runtime._control.recovery_refresh_state(root_id)
                if had_fences or activity or refresh_token is not None:
                    refresh_recovery_inputs(runtime, root_id)
                return
            budget = self._budget(root_id)
            from lagrange_os.runtime.runs.wake import ensure_budget_deadline

            ensure_budget_deadline(runtime, budget)
            evidence = read_recovery_evidence(runtime, root_id)
            if evidence.generation != local.generation:
                self.submit(root_id)
                return
            if self._persist_budget(root_id, budget):
                evidence = read_recovery_evidence(runtime, root_id)
            changed = retire_stale_approvals(runtime, evidence)
            if changed:
                evidence = read_recovery_evidence(runtime, root_id)
            if local.recovery_blocked and normalize_retained_stops(runtime, evidence):
                evidence = read_recovery_evidence(runtime, root_id)
            if reconcile_human_verifications(runtime, evidence):
                evidence = read_recovery_evidence(runtime, root_id)
            if local.effect_answer_token is not None:
                runtime._control.calls.finish_effect_answers(root_id, local.effect_answer_token)
            records = blocking_records(evidence)
            from lagrange_os.runtime.operations.cancellation import request_stop
            from lagrange_os.runtime.operations.controls import request_query

            if local.recovery_blocked:
                request_stop(
                    runtime,
                    root_id,
                    reason="Recovery is waiting for original owners to stop.",
                    recovery_generation=evidence.generation,
                )
            for record in records:
                if record.ref.status == "pending":
                    request_query(
                        runtime,
                        record,
                        generation=evidence.generation,
                        deadline_at=budget.deadline_at,
                    )
            from lagrange_os.runtime.recovery.business import schedule

            if terminalize_affected_branches(runtime, evidence) and not schedule(runtime, root_id):
                if resume_planning(runtime, evidence):
                    evidence = read_recovery_evidence(runtime, root_id)
            release_proven_device_fences(runtime, evidence)
            refresh_recovery_inputs(runtime, root_id)
        except RunRevisionConflict:
            # A confirmed competing fact is an effective input; one new worker
            # turn can read its current vector, without a local spin loop.
            self.submit(root_id)
        except RunEvidencePending:
            return
        except StorageError as error:
            if error.code == "revision_conflict":
                self.submit(root_id)
                return
            raise

    def _budget(self, root_id: str) -> ControlBudget:
        runtime = self._runtime
        current = runtime._control.read_budget(root_id, "recovery")
        if current is not None:
            return current
        started = now()
        return runtime._control.reserve_budget(
            root_id,
            "recovery",
            started_at=format_iso(started),
            deadline_at=format_iso(
                started + timedelta(seconds=runtime._scene_profile.recovery_timeout_s)
            ),
            attempt_limit=runtime._scene_profile.max_control_calls,
        )

    def _persist_budget(self, root_id: str, budget: ControlBudget) -> bool:
        facts = self._runtime._state_port.read_facts(root_id)
        metadata = dict(facts.header.metadata)
        value = to_json_dict(budget)
        if metadata.get("recovery_budget") == value:
            return False
        metadata["recovery_budget"] = value
        receipt = self._runtime._state_port.apply(
            root_id,
            RunChanges((SetMetadata(metadata),), now_iso()),
            expected_revision=facts.revision,
        )
        return receipt.changed


def resume_planning(runtime: AgentRuntime, evidence: RecoveryEvidence) -> bool:
    from lagrange_os.runtime.runs.cancellation import resume_recovered_root

    return resume_recovered_root(
        runtime,
        evidence.root_run_id,
        generation=evidence.generation,
        source_revisions=evidence.source_revisions,
        retired_revisions=evidence.retired_revisions,
        runtime_revision=evidence.runtime_revision,
    )
