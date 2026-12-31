"""Independent bounded discovery cursors and proof of each original scope's head."""

from collections import deque
from threading import Lock

from lagrange_os.common.deadline import Deadline
from lagrange_os.runtime.storage import (
    HandoffProgress,
    HandoffReference,
    PendingRecordsPage,
    ReadHandoff,
    StorageScope,
    StorageView,
    UnresolvedCommit,
    UnresolvedCommitsPage,
)
from lagrange_os.runtime.storage.budgets import report_remaining


class RecoveryDiscovery:
    """Retain finite unread pages, never a copy of the persistent responsibility ledger."""

    def __init__(
        self,
        storage: StorageView,
        scope: StorageScope,
        receiver_id: str,
        batch_size: int,
        *,
        page_capacity: int,
    ) -> None:
        self.storage, self.scope = storage, scope
        self.receiver_id, self.batch_size = receiver_id, batch_size
        self._lock = Lock()
        self._history_cursor: str | None = None
        self._history_done = False
        self._history_unvisited: deque[UnresolvedCommit] = deque()
        self._report_cursor: str | None = None
        self._unvisited: deque[HandoffProgress] = deque()
        self._report_capacity = batch_size * page_capacity
        self._leased_reports = 0
        self._history_reading = self._report_reading = False
        self._history_stalled = self._report_stalled = False
        self._reports_started = False

    def history(self, deadline: Deadline) -> UnresolvedCommitsPage:
        """Claim one finite historical page; actual storage I/O never holds the cursor lock."""
        with self._lock:
            if self._history_unvisited:
                items = tuple(
                    self._history_unvisited.popleft()
                    for _ in range(min(self.batch_size, len(self._history_unvisited)))
                )
                return UnresolvedCommitsPage(items, self._history_cursor)
            if self._history_done or self._history_reading:
                return UnresolvedCommitsPage((), None)
            timeout_s = deadline.remaining()
            cursor = self._history_cursor
            self._history_reading = True
        try:
            page = self.storage.list_unresolved_commits(
                self.scope,
                after=cursor,
                limit=self.batch_size,
                timeout_s=timeout_s,
            )
        except BaseException:
            with self._lock:
                self._history_reading = False
                self._history_stalled = True
            raise
        with self._lock:
            self._history_reading = self._history_stalled = False
            self._history_cursor = page.next_cursor
            self._history_done = page.next_cursor is None
        return page

    def reports(
        self, deadline: Deadline, active_scopes: frozenset[str | None]
    ) -> PendingRecordsPage:
        """Lease one page; in-flight and deferred entries consume the same fixed capacity."""
        with self._lock:
            available: list[HandoffProgress] = []
            for _ in range(len(self._unvisited)):
                item = self._unvisited.popleft()
                if item.reference.run_id not in active_scopes and len(available) < self.batch_size:
                    available.append(item)
                else:
                    self._unvisited.append(item)
            if available:
                self._leased_reports += len(available)
                return PendingRecordsPage(tuple(available), self._report_cursor)
            capacity = self._report_capacity - len(self._unvisited) - self._leased_reports
            if (
                self._report_reading
                or capacity <= 0
                or self._unvisited
                and self._report_cursor is None
            ):
                return PendingRecordsPage((), self._report_cursor)
            timeout_s = deadline.remaining()
            cursor, limit = self._report_cursor, min(self.batch_size, capacity)
            self._report_reading = self._reports_started = True
            self._leased_reports += limit
        try:
            page = self.storage.list_pending_records(
                self.scope,
                self.receiver_id,
                after=cursor,
                limit=limit,
                timeout_s=timeout_s,
            )
        except BaseException:
            with self._lock:
                self._leased_reports -= limit
                self._report_reading = False
                self._report_stalled = True
            raise
        with self._lock:
            self._leased_reports += len(page.items) - limit
            self._report_reading = self._report_stalled = False
            self._report_cursor = page.next_cursor
        return page

    def finish_page(self, page: PendingRecordsPage, deferred: tuple[HandoffProgress, ...]) -> None:
        """Return an admitted page's unvisited tail within the same cache allowance."""
        with self._lock:
            self._leased_reports -= len(page.items)
            self._unvisited.extend(deferred)

    def defer_history(self, items: tuple[UnresolvedCommit, ...]) -> None:
        """Retain only the bounded portion not visited within the original pass."""
        with self._lock:
            self._history_unvisited.extend(items)

    def next_cursor(self) -> str | None:
        """Expose a diagnostic outstanding cursor without authorizing polling."""
        with self._lock:
            return self._history_cursor or self._report_cursor

    def continuation(self, active_scopes: frozenset[str | None]) -> bool:
        """Expose accessible unread work; busy scopes and failed actual lookups do not poll."""
        with self._lock:
            history = bool(self._history_unvisited) or (
                not self._history_done and not self._history_reading and not self._history_stalled
            )
            reports = (not self._reports_started or self._report_cursor is not None) and (
                not self._report_reading
                and not self._report_stalled
                and len(self._unvisited) + self._leased_reports < self._report_capacity
            )
            return (
                history
                or reports
                or any(item.reference.run_id not in active_scopes for item in self._unvisited)
            )

    def resolve_history(self, original: UnresolvedCommit, deadline: Deadline) -> None:
        """Look up original facts; only a referenced handoff may be sealed by delivery access."""
        if original.content_digest is None or original.storage_outcome == "not_committed":
            return
        lookup = Deadline(deadline.remaining())
        if original.kind == "handoff_only":
            references: list[HandoffReference] = list(original.handoffs)
            for ack in original.handoff_acks:
                if ack.receiver_id != self.receiver_id or not ack.references:
                    return
                for ref in ack.references:
                    references.append(HandoffReference(ref, ack.receiver_id))
            if not references:
                return
            for reference in dict.fromkeys(references):
                if reference.receiver_id != self.receiver_id:
                    return
                progress = self.storage.read(
                    original.scope,
                    ReadHandoff(reference.reference, reference.receiver_id),
                    timeout_s=deadline.remaining(),
                ).value
                if (
                    not isinstance(progress, HandoffProgress)
                    or progress.reference != reference.reference
                ):
                    return
                # An exhausted pass leaves this entry unvisited. An expired
                # original has no further resolution authority in this owner.
                remaining = lookup.remaining()
                try:
                    lookup.tighten(report_remaining(progress, timeout_s=remaining))
                except TimeoutError:
                    return
        remaining = lookup.remaining()
        try:
            result = self.storage.resolve_commit(
                original.scope, original.commit_id, timeout_s=remaining
            )
        except TimeoutError:
            # The one admitted historical lookup actually ran. Its unknown
            # result is not an unread page and cannot renew a lookup timer.
            return
        if result.status == "committed" and (
            result.receipt is None
            or result.receipt.commit_id != original.commit_id
            or result.receipt.content_digest != original.content_digest
        ):
            raise ValueError("Historical resolution returned another original commit receipt.")

    def is_head(self, progress: HandoffProgress, deadline: Deadline) -> bool:
        """Use maintained persistent order, not the current page's temporary blocked set."""
        scope = StorageScope(self.scope.runtime_instance_id, progress.reference.run_id)
        page = self.storage.list_pending_records(
            scope, self.receiver_id, limit=1, timeout_s=deadline.remaining()
        )
        return bool(page.items) and page.items[0].reference == progress.reference

    def scope_ready(self, progress: HandoffProgress, deadline: Deadline) -> bool:
        """A sealed reservation for this very head is not proof of transfer or a self-dependency."""
        scope = StorageScope(self.scope.runtime_instance_id, progress.reference.run_id)
        reference = HandoffReference(progress.reference, self.receiver_id)
        cursor = None
        while True:
            page = self.storage.list_unresolved_commits(
                scope, after=cursor, limit=self.batch_size, timeout_s=deadline.remaining()
            )
            for original in page.items:
                if original.scope != scope:
                    # Runtime-owned entries precede all Run scopes in the public order.
                    if scope.run_id is None:
                        return True
                    raise ValueError("Scoped discovery returned another original Run.")
                covers_head = reference in original.handoffs or any(
                    progress.reference in ack.references
                    or (
                        not ack.references
                        and progress.sequence > 0
                        and progress.sequence <= ack.acked_seq
                    )
                    for ack in original.handoff_acks
                )
                if not (
                    original.kind == "handoff_only"
                    and original.content_digest is not None
                    and original.storage_outcome == "not_committed"
                    and (original.handoffs or original.handoff_acks)
                    and covers_head
                    and all(
                        item.receiver_id == self.receiver_id
                        and item.reference.run_id == scope.run_id
                        for item in original.handoffs
                    )
                    and all(
                        ack.receiver_id == self.receiver_id and ack.run_id == scope.run_id
                        for ack in original.handoff_acks
                    )
                ):
                    return False
            if page.next_cursor is None:
                return True
            if page.next_cursor == cursor:
                raise ValueError("Original unresolved cursor did not advance.")
            cursor = page.next_cursor
