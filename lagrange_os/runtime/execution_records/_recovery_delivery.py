"""Original per-scope delivery and finite ownership of actual receipt persistence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from threading import Lock
from typing import Literal, cast, get_args
from uuid import uuid4

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.errors import StructuredError
from lagrange_os.harness.session.reporting import (
    ExecutionRecord,
    ExecutionRecordResult,
    ExecutionRecordSink,
)
from lagrange_os.runtime.contracts.execution import (
    ChildRunRegistration,
    ChildRunRegistrationResult,
    RegistrationReceiptReader,
    RootRunRegistration,
    RuntimeRegistration,
    validate_registration_receipt,
)
from lagrange_os.runtime.control import RuntimeControl
from lagrange_os.runtime.execution_records.delivery import terminal_update
from lagrange_os.runtime.storage import (
    HandoffAck,
    HandoffProgress,
    HandoffUpdate,
    OriginalRecord,
    OriginalRef,
    ReadHandoff,
    ReadOriginal,
    StorageCommit,
    StorageCommitResult,
    StorageScope,
    StorageView,
    TerminalReason,
    storage_commit_digest,
)
from lagrange_os.runtime.storage.budgets import (
    delivery_remaining,
    exhausted,
    handoff_update,
    progress_changed,
    registration_update,
    report_remaining,
)


@dataclass(frozen=True)
class PendingDelivery:
    """One handoff submission and its fixed remaining confirmation authority."""

    request: StorageCommit
    phase: Literal["handoff", "registration_ack"]
    deadline: Deadline
    resolution_attempts: int = 0
    sealed: bool = False
    references: tuple[OriginalRef, ...] = ()


@dataclass(frozen=True)
class DeliveryOutcome:
    """Facts returned by one original delivery step, without implicit scheduling."""

    transferred: bool = False
    retryable: bool = False
    deferred: bool = False
    terminal: bool = False


class RecoveryDelivery:
    """Bound actual scope use separately from retained uncertain receipt candidates."""

    def __init__(
        self,
        storage: StorageView,
        control: RuntimeControl,
        sink: ExecutionRecordSink,
        registration_reader: RegistrationReceiptReader | None,
        receiver_id: str,
        timeout_s: float,
        attempt_limit: int,
        capacity: int,
    ) -> None:
        self.storage, self.control, self.sink = storage, control, sink
        self.registration_reader, self.receiver_id = registration_reader, receiver_id
        self.timeout_s, self.attempt_limit, self.capacity = timeout_s, attempt_limit, capacity
        self._lock = Lock()
        self._active: set[str | None] = set()
        self._reserved: set[str | None] = set()
        self._pending: dict[str | None, PendingDelivery] = {}

    def pending(self) -> tuple[PendingDelivery, ...]:
        """Snapshot the bounded candidates still owning their actual receipt or commit."""
        with self._lock:
            return tuple(self._pending.values())

    def pending_for(self, run_id: str | None) -> PendingDelivery | None:
        """Find the retained original candidate for one exact scope."""
        with self._lock:
            return self._pending.get(run_id)

    def enter(self, run_id: str | None) -> Literal["entered", "active", "full"]:
        """Reserve one actual scope call without discarding an existing receipt."""
        with self._lock:
            if run_id in self._active:
                return "active"
            if run_id not in self._reserved and len(self._reserved) >= self.capacity:
                return "full"
            self._active.add(run_id)
            self._reserved.add(run_id)
            return "entered"

    def active_scopes(self) -> frozenset[str | None]:
        """Snapshot actual scope calls so unread busy tails do not create polling loops."""
        with self._lock:
            return frozenset(self._active)

    def leave(self, run_id: str | None) -> None:
        """Release the actual call; an uncertain receipt keeps its candidate capacity."""
        with self._lock:
            self._active.remove(run_id)
            if run_id not in self._pending:
                self._reserved.remove(run_id)

    def retryable(self, candidate: PendingDelivery) -> bool:
        """Check the original save deadline and finite resolution attempts without I/O."""
        if candidate.resolution_attempts >= self.attempt_limit:
            return False
        try:
            candidate.deadline.remaining()
        except TimeoutError:
            return False
        return True

    def deliver(self, progress: HandoffProgress, deadline: Deadline) -> DeliveryOutcome:
        """Classify the original, then deliver only an eligible execution report."""
        if progress.terminal_reason is not None:
            return DeliveryOutcome(terminal=True)
        if progress.acked:
            return DeliveryOutcome(True)
        try:
            remaining = deadline.remaining()
        except TimeoutError:
            return DeliveryOutcome(retryable=True)
        try:
            original_deadline = Deadline(report_remaining(progress, timeout_s=remaining))
        except TimeoutError:
            # The original's persisted budget is spent: close it; never ACK or replay.
            return self._terminal(progress, "budget_exhausted", Deadline(self.timeout_s))
        try:
            original = self._read_original(progress, original_deadline)
        except TimeoutError:
            return DeliveryOutcome(retryable=self._report_retry(progress))
        if isinstance(
            original.payload, (RuntimeRegistration, RootRunRegistration, ChildRunRegistration)
        ):
            try:
                return self._registration(progress, original, original_deadline)
            except TimeoutError:
                return DeliveryOutcome(retryable=self._report_retry(progress))
        if exhausted(progress):
            return self._terminal(progress, "budget_exhausted", Deadline(self.timeout_s))
        if type(original.payload) not in get_args(ExecutionRecord):
            return DeliveryOutcome()
        try:
            return self._send(progress, original, original_deadline)
        except TimeoutError:
            return DeliveryOutcome(retryable=self._report_retry(progress))

    def _read_original(self, progress: HandoffProgress, deadline: Deadline) -> OriginalRecord:
        original = self.storage.read(
            self.scope(progress.reference.run_id),
            ReadOriginal(progress.reference),
            timeout_s=deadline.remaining(),
        ).value
        if not isinstance(original, OriginalRecord) or original.reference != progress.reference:
            raise ValueError("Delivery requires its exact canonical original.")
        if self.receiver_id not in original.receivers or (
            original.started_at,
            original.deadline_at,
            original.attempt_limit,
        ) != (progress.started_at, progress.deadline_at, progress.attempt_limit):
            raise ValueError("Original report and receiver responsibility budgets differ.")
        return original

    def _registration(
        self, progress: HandoffProgress, original: OriginalRecord, deadline: Deadline
    ) -> DeliveryOutcome:
        reader = self.registration_reader
        payload = original.payload
        assert isinstance(payload, (RuntimeRegistration, RootRunRegistration, ChildRunRegistration))
        if reader is None:
            return DeliveryOutcome()
        if isinstance(payload, RootRunRegistration):
            try:
                deadline.tighten(delivery_remaining(progress, timeout_s=deadline.remaining()))
            except TimeoutError:
                return self._terminal(progress, "budget_exhausted", Deadline(self.timeout_s))
        if isinstance(payload, RuntimeRegistration):
            if (
                progress.reference.run_id is not None
                or payload.context.runtime_instance_id != self.control.runtime_id
            ):
                raise ValueError("Runtime registration original belongs to another scope.")
        elif payload.run_id != progress.reference.run_id:
            raise ValueError("Run registration original belongs to another scope.")
        try:
            receipt = reader.read_registration_receipt(payload, timeout_s=deadline.remaining())
            if receipt is None and isinstance(payload, ChildRunRegistration):
                receipt = reader.register_child_run(payload, timeout_s=deadline.remaining())
                deadline = Deadline(self.timeout_s)
        except Exception:
            return DeliveryOutcome(retryable=self._report_retry(progress))
        if receipt is None:
            return DeliveryOutcome()
        validate_registration_receipt(payload, receipt)
        if receipt.status == "pending":
            return DeliveryOutcome(retryable=True)
        if (
            isinstance(receipt, ChildRunRegistrationResult)
            and receipt.status == "confirmed"
            and receipt.external_run_id is None
        ):
            raise ValueError("Historical child confirmation requires its external mapping.")
        # Recovery settles only the original handoff. It cannot publish a Run binding.
        result = self._commit(
            registration_update(progress, receipt),
            None,
            "registration_ack",
            deadline,
            references=(progress.reference,),
        )
        return DeliveryOutcome(
            transferred=result.status == "committed" and receipt.status == "confirmed",
            terminal=result.status == "committed" and receipt.status == "rejected",
        )

    def _send(
        self, progress: HandoffProgress, original: OriginalRecord, deadline: Deadline
    ) -> DeliveryOutcome:
        timeout_s = report_remaining(progress, timeout_s=deadline.remaining())
        try:
            receipt = self.sink.record_execution(
                cast(ExecutionRecord, original.payload), timeout_s=timeout_s
            )
        except Exception:
            receipt = ExecutionRecordResult(
                progress.reference.record_id,
                "pending",
                StructuredError(
                    "delivery.receiver_unconfirmed",
                    "Original receiver outcome remains unknown.",
                    source="runtime",
                ),
            )
        if (
            not isinstance(receipt, ExecutionRecordResult)
            or receipt.record_id != progress.reference.record_id
        ):
            raise ValueError("Receiver returned an unrelated original receipt.")
        return self._save_receipt(progress, receipt)

    def _save_receipt(
        self, progress: HandoffProgress, receipt: ExecutionRecordResult
    ) -> DeliveryOutcome:
        # A real external return earns one save window. Reading a historical
        # registration proof retains only its original Handoff deadline.
        saving = Deadline(self.timeout_s)
        update: HandoffUpdate | None = None
        ack: HandoffAck | None = None
        if receipt.status == "confirmed":
            ack = self._ack(progress, references=(progress.reference,))
        elif receipt.status == "durable":
            update = handoff_update(progress, receipt.status, receipt.error)
            ack = self._ack(progress)
        elif receipt.status == "rejected":
            update = terminal_update(progress, "receiver_rejected", receipt.error)
            ack = self._ack(progress)
        else:
            update = handoff_update(progress, receipt.status, receipt.error)
            if not progress_changed(progress, update):
                return DeliveryOutcome(retryable=self._report_retry(progress))
        result = self._commit(update, ack, "handoff", saving, references=(progress.reference,))
        retryable = False
        if result.status == "committed" and not receipt.responsibility_transferred:
            retryable = self._report_retry(replace(progress, status=receipt.status))
        return DeliveryOutcome(
            transferred=result.status == "committed" and receipt.responsibility_transferred,
            retryable=retryable,
            terminal=result.status == "committed" and receipt.status == "rejected",
        )

    def _terminal(
        self, progress: HandoffProgress, reason: TerminalReason, saving: Deadline
    ) -> DeliveryOutcome:
        update = terminal_update(progress, reason)
        ack = self._ack(progress) if progress.sequence >= 1 else None
        result = self._commit(update, ack, "handoff", saving, references=(progress.reference,))
        return DeliveryOutcome(
            retryable=result.status == "unknown", terminal=result.status == "committed"
        )

    def _ack(
        self, progress: HandoffProgress, *, references: tuple[OriginalRef, ...] = ()
    ) -> HandoffAck:
        if progress.sequence < 1:
            raise ValueError("A confirmed report requires its canonical shard sequence.")
        return HandoffAck(
            progress.reference.run_id, self.receiver_id, progress.sequence, references=references
        )

    def _report_retry(self, progress: HandoffProgress) -> bool:
        if progress.status == "rejected" or exhausted(progress):
            return False
        try:
            report_remaining(progress, timeout_s=self.timeout_s)
        except TimeoutError:
            return False
        return True

    def _commit(
        self,
        update: HandoffUpdate | None,
        ack: HandoffAck | None,
        phase: Literal["handoff", "registration_ack"],
        deadline: Deadline,
        *,
        responsibility: Deadline | None = None,
        resolution_attempts: int = 0,
        references: tuple[OriginalRef, ...] = (),
    ) -> StorageCommitResult:
        timeout_s = deadline.remaining()
        if update is not None:
            run_id = update.reference.run_id
        else:
            assert ack is not None
            run_id = ack.run_id
        request = StorageCommit(
            f"recovery-delivery:{uuid4().hex}",
            self.scope(run_id),
            (),
            handoffs=(update,) if update is not None else (),
            handoff_acks=(ack,) if ack is not None else (),
        )
        candidate = PendingDelivery(
            request,
            phase,
            responsibility or deadline,
            resolution_attempts,
            references=references,
        )
        self._retain(candidate)
        try:
            result = self.storage.commit(request, timeout_s=timeout_s)
        except Exception:
            result = StorageCommitResult("unknown", reason="storage_io_unconfirmed")
        except BaseException:
            self._finish(candidate, StorageCommitResult("unknown"))
            raise
        return self._finish(candidate, result)

    def resolve(self, candidate: PendingDelivery, deadline: Deadline) -> DeliveryOutcome:
        """Resolve one retained original without refreshing its confirmation authority."""
        if not self.retryable(candidate):
            return DeliveryOutcome()
        attempt = Deadline(min(deadline.remaining(), candidate.deadline.remaining()))
        candidate = replace(candidate, resolution_attempts=candidate.resolution_attempts + 1)
        self._retain(candidate)
        if candidate.sealed:
            return self._retry_ack(candidate, attempt)
        try:
            result = self.storage.resolve_commit(
                candidate.request.scope, candidate.request.commit_id, timeout_s=attempt.remaining()
            )
        except Exception:
            result = StorageCommitResult("unknown", reason="storage_resolution_unconfirmed")
        except BaseException:
            self._finish(candidate, StorageCommitResult("unknown"))
            raise
        result = self._finish(candidate, result)
        if result.status == "unknown":
            return DeliveryOutcome(retryable=self.retryable(candidate))
        if result.status in {"not_committed", "conflict"}:
            return self._retry_ack(replace(candidate, sealed=True), attempt)
        return DeliveryOutcome(
            result.status == "committed" and _transferred(candidate.request),
            self.retryable(candidate),
        )

    def _retry_ack(self, candidate: PendingDelivery, deadline: Deadline) -> DeliveryOutcome:
        """Retry only the held real receipt, with the same save deadline and counter."""
        self._retain(candidate)
        try:
            candidate.deadline.remaining()
            rebuilt: list[HandoffUpdate] = []
            for update in candidate.request.handoffs:
                current = self.storage.read(
                    candidate.request.scope,
                    ReadHandoff(update.reference, self.receiver_id),
                    timeout_s=deadline.remaining(),
                ).value
                if not isinstance(current, HandoffProgress):
                    return DeliveryOutcome()
                if (current.started_at, current.deadline_at, current.attempt_limit) != (
                    update.started_at,
                    update.deadline_at,
                    update.attempt_limit,
                ):
                    raise ValueError("The held receipt cannot change original handoff budgets.")
                if current.terminal_reason == update.terminal_reason and (
                    current.status == update.status and current.attempts >= update.attempts
                ):
                    continue
                if current.status in {"durable", "confirmed"} and update.status in {
                    "durable",
                    "confirmed",
                }:
                    continue
                rebuilt.append(
                    replace(
                        update,
                        expected_revision=current.revision,
                        attempts=max(update.attempts, current.attempts),
                    )
                )
            if not rebuilt and not candidate.request.handoff_acks:
                with self._lock:
                    self._pending.pop(candidate.request.scope.run_id, None)
                return DeliveryOutcome(_transferred(candidate.request))
            result = self._resubmit(candidate, rebuilt, deadline)
        except TimeoutError:
            return DeliveryOutcome(retryable=self.retryable(candidate))
        retained = self.pending_for(candidate.request.scope.run_id)
        return DeliveryOutcome(
            result.status == "committed" and _transferred(candidate.request),
            retained is not None and self.retryable(retained),
        )

    def _resubmit(
        self, candidate: PendingDelivery, rebuilt: list[HandoffUpdate], deadline: Deadline
    ) -> StorageCommitResult:
        request = replace(
            candidate.request,
            commit_id=f"recovery-delivery:{uuid4().hex}",
            handoffs=tuple(rebuilt),
        )
        return self._commit(
            request.handoffs[0] if request.handoffs else None,
            request.handoff_acks[0] if request.handoff_acks else None,
            candidate.phase,
            deadline,
            responsibility=candidate.deadline,
            resolution_attempts=candidate.resolution_attempts,
            references=candidate.references,
        )

    def _retain(self, candidate: PendingDelivery) -> None:
        with self._lock:
            self._pending[candidate.request.scope.run_id] = candidate

    def _finish(
        self, candidate: PendingDelivery, result: StorageCommitResult
    ) -> StorageCommitResult:
        if not isinstance(result, StorageCommitResult):
            result = StorageCommitResult("unknown", reason="invalid_commit_result")
        if result.status == "committed":
            receipt = result.receipt
            expected = tuple(
                HandoffProgress(
                    update.reference,
                    update.receiver_id,
                    update.expected_revision + 1,
                    update.status,
                    update.attempts,
                    deadline_at=update.deadline_at,
                    error=update.error,
                    attempt_limit=update.attempt_limit,
                    started_at=update.started_at,
                    terminal_reason=update.terminal_reason,
                    terminal_at=update.terminal_at,
                )
                for update in candidate.request.handoffs
            )
            acks = {
                (ack.run_id, ack.receiver_id): ack.acked_seq
                for ack in candidate.request.handoff_acks
            }
            returned = (
                {}
                if receipt is None
                else {(ack.run_id, ack.receiver_id): ack.acked_seq for ack in receipt.handoff_acks}
            )
            if (
                receipt is None
                or receipt.commit_id != candidate.request.commit_id
                or receipt.content_digest != storage_commit_digest(candidate.request)
                or receipt.revisions
                or receipt.handoffs != expected
                or set(returned) != set(acks)
                or any(returned[key] < value for key, value in acks.items())
            ):
                result = StorageCommitResult("unknown", reason="invalid_original_receipt")
        if result.status in {"conflict", "not_committed"}:
            self._retain(replace(candidate, sealed=True))
        elif result.status != "unknown":
            with self._lock:
                self._pending.pop(candidate.request.scope.run_id, None)
        return result

    def scope(self, run_id: str | None = None) -> StorageScope:
        """Address the original Runtime or Run, without constructing either."""
        return StorageScope(self.control.runtime_id, run_id)


def _transferred(request: StorageCommit) -> bool:
    return any(ack.references for ack in request.handoff_acks) or any(
        update.status in {"durable", "confirmed"} for update in request.handoffs
    )
