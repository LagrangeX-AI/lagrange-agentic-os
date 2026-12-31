"""Delivery-only reopening of original reports, with no execution constructors."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Lock
from uuid import uuid4

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.harness.session.reporting import ExecutionRecordSink
from lagrange_os.runtime.contracts.execution import RegistrationReceiptReader
from lagrange_os.runtime.control import RuntimeControl
from lagrange_os.runtime.control.work import WorkTicket
from lagrange_os.runtime.execution_records._recovery_delivery import (
    DeliveryOutcome,
    RecoveryDelivery,
)
from lagrange_os.runtime.execution_records._recovery_discovery import RecoveryDiscovery
from lagrange_os.runtime.storage import (
    HandoffProgress,
    HandoffReference,
    PendingRecordsPage,
    StorageCloseResult,
    StorageLocator,
    StorageProvider,
    StorageScope,
    StorageView,
    UnresolvedCommit,
    storage_commit_digest,
)
from lagrange_os.runtime.storage.budgets import report_remaining

_LOGGER = get_structured_logger(__name__)


@dataclass(frozen=True)
class RecoveryDeliveryResult:
    """One bounded pass; transferred reports confer no permission to execute.

    continuation identifies unread finite pages, not blocked obligations.
    retryable permits bounded App backoff for a dependency or retryable I/O.
    pending alone never authorizes a timer or another receiver call.
    """

    transferred: int
    pending: int
    unresolved_commit_id: str | None = None
    unresolved_commits: tuple[UnresolvedCommit, ...] = ()
    next_cursor: str | None = None
    continuation: bool = False
    retryable: bool = False


class ExecutionDeliveryRecovery:
    """Borrow a trusted provider and fixed receiver to hand off existing originals.

    The caller matches the complete locator against its trusted provider registry.
    This object opens only ``delivery`` access and constructs no Runtime, Run,
    Harness, plugin or device. Calls are synchronous and bounded; the App owns
    scheduling. Actual I/O retains its resource user until return; an unknown
    outcome then retains its original durable obligation without a fictitious user.
    """

    def __init__(
        self,
        *,
        locator: StorageLocator,
        trusted_locator: StorageLocator,
        provider: StorageProvider,
        receiver_id: str,
        sink: ExecutionRecordSink,
        timeout_s: float,
        attempt_limit: int,
        batch_size: int = 64,
        scope_capacity: int = 1,
        registration_reader: RegistrationReceiptReader | None = None,
    ) -> None:
        if locator != trusted_locator:
            raise ValueError("Recovery requires the exact trusted original storage locator.")
        if (
            not receiver_id
            or type(attempt_limit) is not int
            or attempt_limit < 1
            or type(batch_size) is not int
            or not 1 <= batch_size <= 128
        ):
            raise ValueError("Delivery recovery requires a receiver and finite positive budgets.")
        if type(scope_capacity) is not int or scope_capacity < 1:
            raise ValueError("Recovery scope capacity must be a positive integer.")
        Deadline(timeout_s)
        self.locator = locator
        self.receiver_id = receiver_id
        self._timeout_s = timeout_s
        self._batch_size = batch_size
        self._storage: StorageView = provider.open(
            locator.namespace, create=False, mode="delivery", timeout_s=timeout_s
        )
        self._control = RuntimeControl(
            locator.namespace.runtime_instance_id, acceptance_limit=scope_capacity
        )
        self._control.resources.register_resource("delivery-storage", handle=self._storage)
        self._control.resources.register_resource("delivery-receiver", handle=sink)
        self._delivery = RecoveryDelivery(
            self._storage,
            self._control,
            sink,
            registration_reader,
            receiver_id,
            timeout_s,
            attempt_limit,
            scope_capacity,
        )
        self._discovery = RecoveryDiscovery(
            self._storage, self._scope(), receiver_id, batch_size, page_capacity=scope_capacity
        )
        self._closed: StorageCloseResult | None = None
        self._close_deadline: Deadline | None = None
        self._close_io_deadline: Deadline | None = None
        self._close_cursor: str | None = None
        self._close_pending_listed: set[tuple[StorageScope, str]] = set()
        self._close_scan_done = False
        self._close_records_page: PendingRecordsPage | None = None
        self._close_progress_lock = Lock()
        self._close_progress_callbacks: dict[object, Callable[[], None]] = {}

    def close_progress(self) -> StorageCloseResult | None:
        """Read the actual storage close result, or None before it returns, without I/O."""
        for resource in self._control.resources.snapshot():
            if resource.resource_id == "delivery-storage":
                outcome = resource.latest_outcome
                return outcome if isinstance(outcome, StorageCloseResult) else None
        return None

    def subscribe_close_progress(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register a lock-free wakeup and immediately signal; return idempotent unsubscribe.

        Actual drain exit and changed storage close results signal again. Wakes do
        not authorize another drain, renew a budget, or prove that storage closed.
        """
        if not callable(callback):
            raise TypeError("Close progress callback must be callable.")
        token = object()
        with self._close_progress_lock:
            self._close_progress_callbacks[token] = callback
        self._signal_close_progress(callback)

        def unsubscribe() -> None:
            with self._close_progress_lock:
                self._close_progress_callbacks.pop(token, None)

        return unsubscribe

    def _notify_close_progress(self) -> None:
        with self._close_progress_lock:
            callbacks = tuple(self._close_progress_callbacks.values())
        for callback in callbacks:
            self._signal_close_progress(callback)

    @staticmethod
    def _signal_close_progress(callback: Callable[[], None]) -> None:
        try:
            callback()
        except Exception as error:
            _LOGGER.error(
                "Close progress listener failed.",
                extra=structured_log_extra(error_type=type(error).__name__),
            )

    def drain(self, *, timeout_s: float | None = None) -> RecoveryDeliveryResult:
        """Advance finite discovery pages and available scopes; never create execution.

        Actual calls consume scope capacity until return. Unknown real receipts
        retain bounded candidate capacity and their original save deadline; full
        candidate capacity backpressures new sends without inventing live users.
        """
        if self._closed is not None:
            return RecoveryDeliveryResult(
                0,
                self._closed.pending_record_count + self._closed.unresolved_commit_count,
                self._closed.unresolved_commit_ids[0]
                if self._closed.unresolved_commit_ids
                else None,
                self._closed.unresolved_commits,
                self._closed.next_cursor,
            )
        if self._close_deadline is not None:
            return RecoveryDeliveryResult(0, 1)
        deadline = Deadline(self._timeout_s if timeout_s is None else timeout_s)
        deadline.tighten(self._timeout_s)
        try:
            ticket, owner = self._control.work.request("delivery", f"scan:{uuid4().hex}")
        except BufferError:
            return RecoveryDeliveryResult(0, 1)
        except RuntimeError:
            if self._close_deadline is not None:
                return RecoveryDeliveryResult(0, 1)
            raise
        if not owner or not self._control.work.start(ticket):
            return RecoveryDeliveryResult(0, 1)
        try:
            use = self._control.resources.acquire_resources(
                ("delivery-storage", "delivery-receiver")
            )
            try:
                return self._drain(deadline)
            finally:
                self._control.resources.release_resources(use)
        finally:
            self._finish_drain(ticket)

    def _drain(self, deadline: Deadline) -> RecoveryDeliveryResult:
        transferred, retryable = 0, False
        visited: set[str | None] = set()
        history: tuple[UnresolvedCommit, ...] = ()
        remaining = 0
        try:
            for candidate in self._delivery.pending():
                run_id = candidate.request.scope.run_id
                if self._delivery.enter(run_id) == "entered":
                    visited.add(run_id)
                    try:
                        outcome = self._delivery.resolve(candidate, deadline)
                        transferred += outcome.transferred
                        retryable |= outcome.retryable
                    finally:
                        self._delivery.leave(run_id)
            historical = self._discovery.history(deadline)
            history = historical.items
            for index, original in enumerate(history):
                try:
                    retained = self._delivery.pending_for(original.scope.run_id)
                    if retained is not None and retained.request.commit_id == original.commit_id:
                        continue
                    self._discovery.resolve_history(original, deadline)
                except TimeoutError:
                    self._discovery.defer_history(history[index:])
                    raise
            page = self._discovery.reports(deadline, self._delivery.active_scopes())
            remaining = len(page.items)
            deferred: list[HandoffProgress] = []
            try:
                for index, progress in enumerate(page.items):
                    try:
                        deadline.remaining()
                        if progress.reference.run_id in visited:
                            continue
                        outcome = self._advance(progress, deadline)
                        if outcome.deferred:
                            deferred.append(progress)
                        remaining -= int(outcome.transferred or outcome.terminal)
                        transferred += outcome.transferred
                        retryable |= outcome.retryable
                    except TimeoutError:
                        deferred.extend(page.items[index:])
                        raise
            finally:
                self._discovery.finish_page(page, tuple(deferred))
        except TimeoutError:
            pass
        pending = self._delivery.pending()
        retryable |= any(self._delivery.retryable(item) for item in pending)
        return RecoveryDeliveryResult(
            transferred,
            remaining + len(history) + len(pending),
            pending[0].request.commit_id if pending else history[0].commit_id if history else None,
            history,
            self._discovery.next_cursor(),
            self._discovery.continuation(self._delivery.active_scopes()),
            retryable,
        )

    def _advance(self, progress: HandoffProgress, deadline: Deadline) -> DeliveryOutcome:
        remaining = deadline.remaining()
        try:
            original = Deadline(report_remaining(progress, timeout_s=remaining))
        except TimeoutError:
            # Close an expired head with budget_exhausted so later still-valid
            # records on the same shard are not permanently blocked.
            original = Deadline(remaining)
        run_id = progress.reference.run_id
        admission = self._delivery.enter(run_id)
        if admission != "entered":
            return DeliveryOutcome(deferred=admission == "active")
        try:
            if not self._discovery.is_head(progress, original):
                return DeliveryOutcome()
            if not self._discovery.scope_ready(progress, original):
                return DeliveryOutcome()
            return self._delivery.deliver(progress, original)
        finally:
            self._delivery.leave(run_id)

    def _finish_drain(self, ticket: WorkTicket) -> None:
        # Consume the coalesced notification without starting another I/O pass.
        if self._control.work.finish(ticket):
            self._control.work.start(ticket)
            self._control.work.finish(ticket)
        self._control.work.leave(ticket)
        # Synchronous callers own their rejected attempt; there is no dispatcher
        # to consume the generic capacity wake or schedule a replacement worker.
        if self._control.work.take_capacity_pressure("delivery"):
            self._control.work.finish_capacity_handoff("delivery")
        idle = self._control.work.is_idle()
        with self._close_progress_lock:
            if idle and self._close_deadline is not None and self._close_io_deadline is None:
                try:
                    self._close_deadline.remaining()
                except TimeoutError:
                    # Only this actual exit can qualify the first safe view cleanup.
                    self._close_io_deadline = Deadline(self._timeout_s)
        self._notify_close_progress()

    def close(self, *, timeout_s: float | None = None) -> StorageCloseResult:
        """Close actual access, optionally narrowing its existing positive finite I/O budget.

        Persistent unresolved obligations remain enumerable. A completed close
        includes a finite original-receiver pending page, independently of the
        commit page and backend all-receiver counts. Enumeration timeout returns
        closed=False; its empty fields are not proof that the backlog is empty.
        Actual returned receipts still held only in memory prevent access release;
        after their fixed save budget expires the owner stays pending for manual
        handling and starts no automatic I/O. Before enumeration, counts and empty
        fields are not a complete backlog result. Repeated close cannot renew budgets.
        """
        if self._closed is not None:
            return self._closed
        with self._close_progress_lock:
            if self._close_deadline is None:
                deadline = Deadline(self._timeout_s if timeout_s is None else timeout_s)
                deadline.tighten(self._timeout_s)
                self._close_deadline = deadline
            elif timeout_s is not None:
                (self._close_io_deadline or self._close_deadline).tighten(timeout_s)
        self._control.work.seal_admission()
        if self._control.work.pending():
            ids = tuple(item.request.commit_id for item in self._delivery.pending())
            return StorageCloseResult(False, 1, ids)
        if not self._control.work.close_if_idle():
            return StorageCloseResult(False, 1)
        deadline = self._close_io_deadline or self._close_deadline
        if not self._settle_actual_receipts(deadline):
            candidates = tuple(item for item in self._delivery.pending() if item.phase == "handoff")
            return StorageCloseResult(
                False,
                0,
                tuple(item.request.commit_id for item in candidates),
                pending_records=tuple(
                    HandoffReference(reference, self.receiver_id)
                    for item in candidates
                    for reference in item.references
                ),
            )
        try:
            self._locate_pending_for_close(deadline)
            if self._close_records_page is None:
                self._close_records_page = self._storage.list_pending_records(
                    self._scope(),
                    self.receiver_id,
                    limit=self._batch_size,
                    timeout_s=deadline.remaining(),
                )
            timeout_s = deadline.remaining()
        except TimeoutError:
            ids = tuple(item.request.commit_id for item in self._delivery.pending())
            return StorageCloseResult(False, 1, ids)
        return self._close_access(timeout_s)

    def _close_access(self, timeout_s: float) -> StorageCloseResult:
        """Close the actual view once its original receipt and I/O owners permit release."""
        ticket = self._control.resources.claim_resource_close(
            "delivery-storage",
            resume=any(
                value.resource_id == "delivery-storage" and value.close_attempts
                for value in self._control.resources.snapshot()
            ),
        )
        if ticket is None:
            return StorageCloseResult(False, 1)
        try:
            result = self._storage.close(timeout_s=timeout_s)
            result = self._close_responsibilities(result)
        except BaseException:
            self._control.resources.finish_resource_close(ticket, closed=False)
            raise
        previous = self.close_progress()
        self._control.resources.finish_resource_close(ticket, closed=result.closed, outcome=result)
        if result.closed:
            self._closed = result
        if result != previous:
            self._notify_close_progress()
        return result

    def _settle_actual_receipts(self, deadline: Deadline) -> bool:
        """Keep the owner until actual returned receipt content has a durable handoff.

        Registration proof read from the external owner need no new receipt
        ledger here. Only original handoff ACK candidates may be resolved; this
        close path never resolves a candidate into another receiver call.
        """
        candidates = tuple(item for item in self._delivery.pending() if item.phase == "handoff")
        if not candidates:
            return True
        use = self._control.resources.acquire_resources(("delivery-storage",))
        try:
            for candidate in candidates:
                scope = candidate.request.scope.run_id
                if self._delivery.enter(scope) != "entered":
                    continue
                try:
                    self._delivery.resolve(candidate, deadline)
                except TimeoutError:
                    break
                finally:
                    self._delivery.leave(scope)
        finally:
            self._control.resources.release_resources(use)
        return not any(item.phase == "handoff" for item in self._delivery.pending())

    def _close_responsibilities(self, result: StorageCloseResult) -> StorageCloseResult:
        """Attach the observed receiver page and count each retained original at most once."""
        page = self._close_records_page
        assert page is not None
        result = replace(
            result,
            pending_records=tuple(
                HandoffReference(item.reference, item.receiver_id) for item in page.items
            ),
            pending_next_cursor=page.next_cursor,
        )
        for candidate in self._delivery.pending():
            request = candidate.request
            handoffs = tuple(
                HandoffReference(item.reference, item.receiver_id) for item in request.handoffs
            ) or tuple(
                HandoffReference(reference, self.receiver_id) for reference in candidate.references
            )
            original = UnresolvedCommit(
                request.scope,
                request.commit_id,
                storage_commit_digest(request),
                "handoff_only",
                handoffs,
                storage_outcome="not_committed" if candidate.sealed else "unknown",
            )
            if (request.scope, request.commit_id) not in self._close_pending_listed and not any(
                (item.scope, item.commit_id) == (original.scope, original.commit_id)
                for item in result.unresolved_commits
            ):
                result = replace(
                    result,
                    unresolved_commit_ids=(*result.unresolved_commit_ids, request.commit_id),
                    unresolved_commits=(*result.unresolved_commits, original),
                    unresolved_commit_count=result.unresolved_commit_count + 1,
                )
        return result

    def _locate_pending_for_close(self, deadline: Deadline) -> None:
        """Deduplicate bounded local candidates across finite persistent discovery pages."""
        pending = {
            (item.request.scope, item.request.commit_id) for item in self._delivery.pending()
        }
        if not pending or self._close_scan_done:
            return
        use = self._control.resources.acquire_resources(("delivery-storage",))
        try:
            while True:
                page = self._storage.list_unresolved_commits(
                    self._scope(),
                    after=self._close_cursor,
                    limit=self._batch_size,
                    timeout_s=deadline.remaining(),
                )
                self._close_pending_listed.update(
                    (item.scope, item.commit_id)
                    for item in page.items
                    if (item.scope, item.commit_id) in pending
                )
                if pending <= self._close_pending_listed or page.next_cursor is None:
                    self._close_scan_done = True
                    return
                if page.next_cursor == self._close_cursor:
                    raise ValueError("Unresolved commit cursor did not advance.")
                self._close_cursor = page.next_cursor
        finally:
            self._control.resources.release_resources(use)

    def _scope(self, run_id: str | None = None) -> StorageScope:
        return StorageScope(self.locator.namespace.runtime_instance_id, run_id)
