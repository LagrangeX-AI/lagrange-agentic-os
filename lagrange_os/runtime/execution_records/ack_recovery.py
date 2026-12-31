"""Reconcile saved actual ACKs without claiming or resending an original report."""

from dataclasses import dataclass, replace
from threading import Lock
from typing import cast, get_args
from uuid import uuid4

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.harness.session.reporting import (
    ExecutionRecord,
    ExecutionRecordReceipt,
    ExecutionRecordReceiptReader,
    ExecutionRecordReceiptStatus,
)
from lagrange_os.runtime.storage import (
    HandoffProgress,
    HandoffReference,
    HandoffUpdate,
    OriginalRecord,
    OriginalRef,
    ReadHandoff,
    ReadOriginal,
    StorageCloseResult,
    StorageCommit,
    StorageCommitResult,
    StorageLocator,
    StorageProvider,
    StorageScope,
    UnresolvedCommit,
    storage_commit_digest,
)


@dataclass(frozen=True)
class RecordAckRecoveryResult:
    """Exact original outcome; unresolved retains the same uncertain commit identity."""

    reference: OriginalRef
    status: ExecutionRecordReceiptStatus
    commit_id: str | None = None
    reason: str | None = None


class ExecutionRecordAckRecovery:
    """Open delivery-only storage to confirm saved ACKs, never to send reports.

    The App fixes the complete trusted locator, receiver and read-only reader,
    and owns single-instance/execution-domain exclusion. This synchronous owner
    admits one operation at a time. Its finite lookup/CAS budget is independent
    of, and never changes, the original delivery deadline or attempt counter.
    """

    def __init__(
        self,
        *,
        locator: StorageLocator,
        trusted_locator: StorageLocator,
        provider: StorageProvider,
        receiver_id: str,
        reader: ExecutionRecordReceiptReader,
        timeout_s: float,
    ) -> None:
        if locator != trusted_locator:
            raise ValueError("ACK reconciliation requires the exact trusted original locator.")
        if not isinstance(receiver_id, str) or not receiver_id.strip():
            raise ValueError("ACK reconciliation requires a fixed receiver identity.")
        Deadline(timeout_s)
        self.locator, self.receiver_id = locator, receiver_id
        self._reader, self._timeout_s = reader, timeout_s
        self._storage = provider.open(
            locator.namespace, create=False, mode="delivery", timeout_s=timeout_s
        )
        self._lock = Lock()
        self._busy = self._closing = False
        self._closed: StorageCloseResult | None = None
        self._pending: StorageCommit | None = None

    def reconcile_record_ack(
        self, reference: OriginalRef, *, timeout_s: float | None = None
    ) -> RecordAckRecoveryResult:
        """Confirm only exact saved evidence, preserving all original delivery budgets.

        Missing, conflicting or unavailable evidence performs no handoff write.
        An unknown ACK commit is only resolved by its original ID and digest;
        unknown execution-fact commits are neither resolved nor sealed. CAS
        conflicts permit at most three fresh reads within the same call budget.
        Concurrent calls or access after close raise RuntimeError. No Runtime,
        sender, finalizer or delivery wakeup is constructed or called.
        """
        deadline = Deadline(self._timeout_s if timeout_s is None else timeout_s)
        deadline.tighten(self._timeout_s)
        with self._lock:
            if self._busy or self._closing:
                raise RuntimeError("ACK reconciliation access is busy or closing.")
            self._busy = True
        try:
            return self._reconcile(reference, deadline)
        except TimeoutError:
            return self._result(reference, "unresolved", "ack_lookup_timeout")
        finally:
            with self._lock:
                self._busy = False

    def _reconcile(self, reference: OriginalRef, deadline: Deadline) -> RecordAckRecoveryResult:
        scope = StorageScope(self.locator.namespace.runtime_instance_id, reference.run_id)
        if self._pending is not None:
            pending = self._pending
            if pending.handoffs[0].reference != reference:
                return self._result(reference, "unresolved", "another_ack_commit_unresolved")
            return self._resolve_candidate(pending, deadline)
        original = self._storage.read(
            scope, ReadOriginal(reference), timeout_s=deadline.remaining()
        ).value
        if original is None:
            return self._result(reference, "missing", "original_missing")
        if (
            not isinstance(original, OriginalRecord)
            or original.reference != reference
            or self.receiver_id not in original.receivers
            or type(original.payload) not in get_args(ExecutionRecord)
        ):
            return self._result(reference, "conflict", "original_identity_mismatch")
        payload = cast(ExecutionRecord, original.payload)
        if payload.record_id != reference.record_id or payload.run_id != reference.run_id:
            return self._result(reference, "conflict", "original_identity_mismatch")
        receipt = self._reader.read_execution_receipt(payload, timeout_s=deadline.remaining())
        if not self._matches_receipt(original, receipt):
            return self._result(reference, "conflict", "saved_receipt_identity_mismatch")
        if receipt.status != "confirmed":
            return RecordAckRecoveryResult(reference, receipt.status, reason=receipt.reason)
        unresolved = self._resolve_history(scope, original, deadline)
        if unresolved is not None:
            return unresolved
        return self._confirm(scope, original, deadline)

    def _matches_receipt(self, original: OriginalRecord, receipt: ExecutionRecordReceipt) -> bool:
        return isinstance(receipt, ExecutionRecordReceipt) and (
            receipt.record_id,
            receipt.receiver_id,
            receipt.content_digest,
        ) == (
            original.reference.record_id,
            self.receiver_id,
            stable_json_hash(to_json_dict(original.payload)),
        )

    def _resolve_history(
        self, scope: StorageScope, original: OriginalRecord, deadline: Deadline
    ) -> RecordAckRecoveryResult | None:
        cursor = None
        while True:
            page = self._storage.list_unresolved_commits(
                scope, after=cursor, limit=64, timeout_s=deadline.remaining()
            )
            for unresolved in page.items:
                if unresolved.scope.runtime_instance_id != scope.runtime_instance_id:
                    return self._result(
                        original.reference, "conflict", "original_commit_scope_mismatch"
                    )
                if scope.run_id is None and unresolved.scope.run_id is not None:
                    continue
                if unresolved.scope != scope:
                    return self._result(
                        original.reference, "conflict", "original_commit_scope_mismatch"
                    )
                if unresolved.storage_outcome == "not_committed":
                    continue
                if not self._ack_reservation(unresolved, original):
                    return RecordAckRecoveryResult(
                        original.reference,
                        "unresolved",
                        unresolved.commit_id,
                        "original_commit_requires_its_owner",
                    )
                result = self._storage.resolve_commit(
                    unresolved.scope, unresolved.commit_id, timeout_s=deadline.remaining()
                )
                if result.status == "unknown" or not self._matches_history(unresolved, result):
                    return RecordAckRecoveryResult(
                        original.reference,
                        "unresolved",
                        unresolved.commit_id,
                        "original_commit_unconfirmed",
                    )
            if page.next_cursor is None:
                return None
            if page.next_cursor == cursor:
                raise ValueError("Original unresolved-commit cursor did not advance.")
            cursor = page.next_cursor

    def _ack_reservation(self, unresolved: UnresolvedCommit, original: OriginalRecord) -> bool:
        return (
            unresolved.kind == "handoff_only"
            and unresolved.content_digest is not None
            and unresolved.scope
            == StorageScope(self.locator.namespace.runtime_instance_id, original.reference.run_id)
            and unresolved.handoffs == (HandoffReference(original.reference, self.receiver_id),)
        )

    @staticmethod
    def _matches_history(unresolved: UnresolvedCommit, result: StorageCommitResult) -> bool:
        if result.status != "committed":
            return result.status in {"not_committed", "conflict"}
        receipt = result.receipt
        return receipt is not None and (
            receipt.commit_id == unresolved.commit_id
            and receipt.content_digest == unresolved.content_digest
            and not receipt.revisions
            and tuple(
                HandoffReference(item.reference, item.receiver_id) for item in receipt.handoffs
            )
            == unresolved.handoffs
        )

    def _confirm(
        self, scope: StorageScope, original: OriginalRecord, deadline: Deadline
    ) -> RecordAckRecoveryResult:
        for _attempt in range(3):
            progress = self._storage.read(
                scope,
                ReadHandoff(original.reference, self.receiver_id),
                timeout_s=deadline.remaining(),
            ).value
            if not self._matches_progress(original, progress):
                return self._result(original.reference, "conflict", "original_handoff_mismatch")
            assert isinstance(progress, HandoffProgress)
            if progress.status == "confirmed":
                return self._result(original.reference, "confirmed")
            if progress.status == "rejected":
                return self._result(original.reference, "conflict", "original_handoff_rejected")
            request = self._candidate(scope, progress)
            self._pending = request
            try:
                result = self._storage.commit(request, timeout_s=deadline.remaining())
            except Exception:
                return self._result(original.reference, "unresolved", "ack_commit_unconfirmed")
            outcome = self._accept_candidate(request, result)
            if result.status != "conflict" or self._pending is not None:
                return outcome
        return self._result(original.reference, "conflict", "ack_cas_conflict")

    def _matches_progress(self, original: OriginalRecord, progress: object) -> bool:
        return isinstance(progress, HandoffProgress) and (
            progress.reference,
            progress.receiver_id,
            progress.started_at,
            progress.deadline_at,
            progress.attempt_limit,
        ) == (
            original.reference,
            self.receiver_id,
            original.started_at,
            original.deadline_at,
            original.attempt_limit,
        )

    def _candidate(self, scope: StorageScope, progress: HandoffProgress) -> StorageCommit:
        update = HandoffUpdate(
            progress.reference,
            self.receiver_id,
            progress.revision,
            "confirmed",
            progress.attempts,
            started_at=progress.started_at,
            deadline_at=progress.deadline_at,
            attempt_limit=progress.attempt_limit,
        )
        return StorageCommit(f"record-ack:{uuid4().hex}", scope, (), handoffs=(update,))

    def _resolve_candidate(
        self, request: StorageCommit, deadline: Deadline
    ) -> RecordAckRecoveryResult:
        try:
            result = self._storage.resolve_commit(
                request.scope, request.commit_id, timeout_s=deadline.remaining()
            )
        except Exception:
            return self._result(
                request.handoffs[0].reference, "unresolved", "ack_commit_unconfirmed"
            )
        return self._accept_candidate(request, result)

    def _accept_candidate(
        self, request: StorageCommit, result: StorageCommitResult
    ) -> RecordAckRecoveryResult:
        update = request.handoffs[0]
        if isinstance(result, StorageCommitResult) and result.status == "committed":
            expected = HandoffProgress(
                update.reference,
                update.receiver_id,
                update.expected_revision + 1,
                update.status,
                update.attempts,
                started_at=update.started_at,
                deadline_at=update.deadline_at,
                attempt_limit=update.attempt_limit,
            )
            receipt = result.receipt
            if (
                receipt is not None
                and receipt.commit_id == request.commit_id
                and receipt.content_digest == storage_commit_digest(request)
                and receipt.handoffs == (expected,)
                and not receipt.revisions
            ):
                self._pending = None
                return RecordAckRecoveryResult(update.reference, "confirmed", request.commit_id)
        elif isinstance(result, StorageCommitResult) and result.status in {
            "conflict",
            "not_committed",
        }:
            self._pending = None
            return RecordAckRecoveryResult(
                update.reference,
                "conflict" if result.status == "conflict" else "unconfirmed",
                request.commit_id,
                f"ack_commit_{result.status}",
            )
        return self._result(update.reference, "unresolved", "ack_commit_unconfirmed")

    def _result(
        self,
        reference: OriginalRef,
        status: ExecutionRecordReceiptStatus,
        reason: str | None = None,
    ) -> RecordAckRecoveryResult:
        return RecordAckRecoveryResult(
            reference,
            status,
            self._pending.commit_id if self._pending is not None else None,
            reason,
        )

    def close(self, *, timeout_s: float | None = None) -> StorageCloseResult:
        """Seal admission and close actual access; unknown ACKs remain explicitly unsettled.

        A busy call returns closed=False without closing its storage underneath it.
        Closing storage does not prove report delivery or settle an unknown commit.
        """
        deadline = Deadline(self._timeout_s if timeout_s is None else timeout_s)
        deadline.tighten(self._timeout_s)
        with self._lock:
            self._closing = True
            if self._busy:
                return StorageCloseResult(False, 1)
            if self._closed is not None:
                return self._closed
            self._busy = True
        try:
            result = self._storage.close(timeout_s=deadline.remaining())
            if (
                self._pending is not None
                and self._pending.commit_id not in result.unresolved_commit_ids
            ):
                result = replace(
                    result,
                    unresolved_commit_ids=(*result.unresolved_commit_ids, self._pending.commit_id),
                    unresolved_commit_count=result.unresolved_commit_count + 1,
                )
            if result.closed:
                self._closed = result
            return result
        finally:
            with self._lock:
                self._busy = False
