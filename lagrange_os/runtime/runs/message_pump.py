"""Deliver durable Run messages independently of planner and execution-report workers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import replace
from functools import partial
from threading import Event, Thread
from typing import TYPE_CHECKING, Literal

from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.serialization import from_json_dict, to_json_dict
from lagrange_os.harness.loop.signals import RunInput
from lagrange_os.harness.operations.contracts import (
    OperationStatusUpdate,
    apply_device_query_read,
    apply_device_stop_evidence,
    apply_operation_update,
)
from lagrange_os.harness.session.facts import (
    ApplyDeviceStop,
    ApplyOperationUpdate,
    RecordDeviceQueryRead,
    RunChanges,
    RunFactSlice,
    RunReadSet,
    expand_run_reads,
    planning_run_reads,
    required_run_reads,
)
from lagrange_os.harness.session.state_port import (
    RunEvidencePending,
    RunMutationResult,
    RunRevisionConflict,
)
from lagrange_os.runtime.anomalies.index import AnomalyIngestOutcome
from lagrange_os.runtime.control.daemon_executor import DaemonExecutor
from lagrange_os.runtime.runs._child_result_write import terminal_input
from lagrange_os.runtime.runs.state._read_cache import ImmutableValueCache
from lagrange_os.runtime.runs.state.communication import DeliveryRejected, receive_input, rejection
from lagrange_os.runtime.runs.state.inbox import (
    allows_retired_device_evidence,
    allows_retired_device_stop,
    callback_key,
    operation_callback,
)
from lagrange_os.runtime.runs.state.submission import merge_reads
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.runs.state.port import RunStatePortImpl

_LOGGER = get_structured_logger(__name__)
_StorageStage = Literal["inbox-write", "outbox-read", "inbox-read", "outbox-move", "child-spawn"]
_InboxOutcome = RunMutationResult | AnomalyIngestOutcome | None


class RunMessagePump:
    """Scan persisted work and hand each recipient to its own serial writer."""

    def __init__(
        self,
        port: RunStatePortImpl,
        *,
        on_drained: Callable[[], object],
        on_spawn: Callable[[storage.RunOutboxEntry], None],
        apply_anomaly: Callable[[storage.RunInboxEntry], AnomalyIngestOutcome | None],
        on_anomaly: Callable[[AnomalyIngestOutcome], None],
    ) -> None:
        self._port = port
        self._on_drained = on_drained
        self._on_spawn = on_spawn
        self._apply_anomaly = apply_anomaly
        self._on_anomaly = on_anomaly
        self._wake = Event()
        self._seal = Event()
        self._drained = Event()
        self._thread = Thread(target=self._run, name="os-run-inbox", daemon=True)
        self._inbox_cursor = 0
        self._applied_approvals: ImmutableValueCache[str] = ImmutableValueCache()
        self._outbox_cursor = 0
        self._writing: dict[str, Future[_InboxOutcome]] = {}
        self._moving: dict[str, Future[None]] = {}
        self._spawning: dict[int, Future[None]] = {}
        self._spawn_workers = DaemonExecutor(max_workers=4, thread_name_prefix="os-spawn")
        self._needs_poll_retry = False

    def approval_was_applied(self, update: OperationStatusUpdate) -> bool:
        """Recognize exact local redelivery only after the Inbox and Run committed together."""
        key = self._applied_approvals.get(update.operation_id)
        return key is not None and key == callback_key("operation_update", to_json_dict(update))

    def start(self) -> None:
        """Start with a storage scan even when no source Run publishes a new fact."""
        try:
            self._thread.start()
        except BaseException:
            if self._thread.ident is None:
                self._drained.set()
            raise

    def notify(self) -> None:
        """A coalesced notification carries no message ownership."""
        self._wake.set()

    def seal(self, *, timeout_s: float = 0.0) -> bool:
        """Request a final drain after producers settle and expose actual completion."""
        if not self._seal.is_set():
            self._seal.set()
            self.notify()
        return self._drained.wait(timeout_s)

    def _run(self) -> None:
        retry = 0.01
        while True:
            self._wake.clear()
            self._needs_poll_retry = False
            try:
                pending = self.advance()
            except Exception as error:
                _LOGGER.error(
                    "Run message delivery awaits retry.",
                    extra=structured_log_extra(error_type=type(error).__name__),
                )
                pending = True
                self._needs_poll_retry = True
            if not pending and self._seal.is_set():
                # A seal racing the last scan requests one more scan before retiring.
                if self._wake.is_set():
                    continue
                self._spawn_workers.shutdown(wait=False)
                self._drained.set()
                self._on_drained()
                return
            fast_retry = self._needs_poll_retry or self._seal.is_set()
            wait_timeout = retry if fast_retry else (0.25 if pending else None)
            self._wake.wait(wait_timeout)
            retry = min(1.0, retry * 2) if fast_retry else 0.01

    def advance(self) -> bool:
        """Discover each persisted head without waiting for another Run's database write."""
        self._finish_writes()
        self._finish_spawns()
        self._finish_moves()
        read_many = getattr(self._port._storage, "read_many", None)
        if callable(read_many):
            out_query = storage.ReadRunOutbox(after=self._outbox_cursor)
            in_query = storage.ReadRunInbox(after=self._inbox_cursor)
            try:
                with self._port._query_use(None):
                    scope = self._port._scope(None)
                    out_res, in_res = read_many(
                        ((scope, out_query), (scope, in_query)),
                        timeout_s=self._port._call_timeout_s,
                    )
            except storage.StorageError as error:
                self._log_storage_error(
                    "inbox-read",
                    error,
                    identity={"outbox_after": out_query.after, "inbox_after": in_query.after},
                )
                raise
            outgoing = self._dispatch_outbox(outgoing=out_res.value)
            incoming = self._apply_inbox_page(incoming=in_res.value)
        else:
            outgoing = self._dispatch_outbox()
            incoming = self._apply_inbox_page()
        # An unconfirmed write may have no durable message to wake its owner.
        waiting = self._port.wake_pending_writes()
        return bool(waiting or incoming or outgoing or self._writing)

    def _log_storage_error(
        self,
        stage: _StorageStage,
        error: storage.StorageError,
        *,
        identity: Mapping[str, object] | None = None,
    ) -> None:
        _LOGGER.error(
            "Run message delivery awaits retry.",
            extra=structured_log_extra(
                stage=stage,
                storage_error_code=error.code,
                runtime_instance_id=self._port._runtime_instance_id,
                fields=identity,
            ),
        )

    def _finish_moves(self) -> None:
        for target, future in tuple(self._moving.items()):
            if future.done():
                del self._moving[target]
                error = future.exception()
                if error is not None:
                    self._needs_poll_retry = True
                    _LOGGER.warning(
                        "Run Outbox move awaits retry.",
                        extra=structured_log_extra(
                            target_run_id=target, error_type=type(error).__name__
                        ),
                    )

    def _finish_spawns(self) -> None:
        for seq, future in tuple(self._spawning.items()):
            if future.done():
                del self._spawning[seq]
                error = future.exception()
                if error is not None:
                    self._needs_poll_retry = True
                    if isinstance(error, storage.StorageError):
                        self._log_storage_error("child-spawn", error, identity={"outbox_seq": seq})
                        continue
                    _LOGGER.warning(
                        "Child spawn awaits its durable original.",
                        extra=structured_log_extra(seq=seq, error_type=type(error).__name__),
                    )

    def _finish_writes(self) -> None:
        for run_id, future in tuple(self._writing.items()):
            if not future.done():
                continue
            del self._writing[run_id]
            try:
                mutation = future.result()
            except (RunEvidencePending, RunRevisionConflict, BufferError):
                self._needs_poll_retry = True
                self._port._notify_input_settled(run_id)
                continue
            except storage.StorageError as error:
                if error.code == "inbox_conflict":
                    self._needs_poll_retry = True
                    self._port._notify_input_settled(run_id)
                    continue
                raise
            self._publish_inbox_outcome(mutation)

    def _publish_inbox_outcome(self, mutation: _InboxOutcome) -> None:
        if isinstance(mutation, AnomalyIngestOutcome):
            self._on_anomaly(mutation)
        elif mutation is not None:
            self._port._notify_inbox_commit(mutation)

    def _dispatch_outbox(self, *, outgoing: object | None = None) -> bool:
        port = self._port
        query = storage.ReadRunOutbox(after=self._outbox_cursor)
        if outgoing is None:
            try:
                outgoing = port._read(None, query).value
            except storage.StorageError as error:
                self._log_storage_error("outbox-read", error, identity={"after_seq": query.after})
                raise
        if not isinstance(outgoing, tuple):
            raise TypeError("Expected a Run Outbox page.")
        resume_after: int | None = None
        for entry in outgoing:
            if not isinstance(entry, storage.RunOutboxEntry):
                raise TypeError("Expected a Run Outbox original.")
            if entry.message.kind == "spawn_child":
                if port._control.find_snapshot(entry.message.source_run_id) is None:
                    continue
                if entry.seq not in self._spawning:
                    if len(self._spawning) < 4:
                        future = self._spawn_workers.submit(self._on_spawn, entry)
                        self._spawning[entry.seq] = future
                        future.add_done_callback(lambda _future: self.notify())
                    elif resume_after is None:
                        # Resume at the first skipped local spawn.
                        resume_after = entry.seq - 1
                        self._needs_poll_retry = True
                continue
            target = entry.message.target_run_id
            if target not in self._moving:
                future = port._writer.submit_message(target, partial(self._move, target, entry.seq))
                self._moving[target] = future
                future.add_done_callback(lambda _future: self.notify())
        if resume_after is None:
            resume_after = outgoing[-1].seq if len(outgoing) == query.limit else 0
        self._outbox_cursor = resume_after
        if self._outbox_cursor > 0:
            self._needs_poll_retry = True
        return bool(resume_after or self._moving or self._spawning)

    def _move(self, target: str, seq: int) -> None:
        port = self._port
        try:
            with port._query_use(target):
                port._storage.dispatch_run_outbox(
                    port._scope(target), seq, timeout_s=port._call_timeout_s
                )
        except storage.StorageError as error:
            self._log_storage_error(
                "outbox-move", error, identity={"target_run_id": target, "outbox_seq": seq}
            )
            raise

    def _apply_inbox_page(self, *, incoming: object | None = None) -> bool:
        query = storage.ReadRunInbox(after=self._inbox_cursor)
        if incoming is None:
            try:
                incoming = self._port._read(None, query).value
            except storage.StorageError as error:
                self._log_storage_error("inbox-read", error, identity={"after_seq": query.after})
                raise
        if not isinstance(incoming, tuple):
            raise TypeError("Expected a Run Inbox page.")
        wrapped = self._inbox_cursor > 0
        self._inbox_cursor = 0
        for item in incoming:
            if not isinstance(item, storage.RunInboxEntry):
                raise TypeError("Expected a Run Inbox original.")
            if len(incoming) == query.limit:
                self._inbox_cursor = item.seq
            run_id = item.message.target_run_id
            if run_id in self._writing:
                continue
            lane = None if run_id == self._port._runtime_instance_id else run_id
            future = self._port._writer.submit_message(lane, partial(self._consume_head, run_id))
            self._writing[run_id] = future
            future.add_done_callback(lambda _future: self.notify())
        if self._inbox_cursor > 0:
            self._needs_poll_retry = True
        return bool(incoming or wrapped)

    def _consume_head(self, run_id: str) -> _InboxOutcome:
        try:
            original = self._read_inbox_head(run_id)
        except storage.StorageError as error:
            self._log_storage_error("inbox-read", error, identity={"run_id": run_id})
            raise
        if original is None:
            return None
        try:
            return self._consume(original)
        except storage.StorageError as error:
            self._log_storage_error(
                "inbox-write",
                error,
                identity={"run_id": run_id, "inbox_seq": original.seq},
            )
            raise

    def _read_inbox_head(self, run_id: str) -> storage.RunInboxEntry | None:
        head = self._port._read(run_id, storage.ReadRunInbox(limit=1)).value
        if not isinstance(head, tuple):
            raise TypeError("Expected an Inbox sequence page.")
        if not head:
            return None
        original = head[0]
        if not isinstance(original, storage.RunInboxEntry):
            raise TypeError("Expected a Run Inbox original.")
        return original

    def consume_through(self, entry: storage.RunInboxEntry) -> None:
        """Settle an actual control return only after inputs already ordered before it."""
        run_id = entry.message.target_run_id
        if not self._port._writer.owns(run_id):
            raise RuntimeError("Synchronous Inbox settlement requires its recipient writer.")
        if entry.status != "pending":
            return
        while True:
            try:
                head = self._read_inbox_head(run_id)
            except storage.StorageError as error:
                self._log_storage_error(
                    "inbox-read",
                    error,
                    identity={"run_id": run_id, "inbox_seq": entry.seq},
                )
                raise
            if head is None or head.seq > entry.seq:
                return
            try:
                mutation = self._consume(head)
            except storage.StorageError as error:
                self._log_storage_error(
                    "inbox-write",
                    error,
                    identity={"run_id": run_id, "inbox_seq": head.seq},
                )
                raise
            self._publish_inbox_outcome(mutation)
            if head.seq == entry.seq:
                return

    def _consume(self, entry: storage.RunInboxEntry) -> _InboxOutcome:
        port = self._port
        message = entry.message
        if message.kind == "anomaly":
            return self._apply_anomaly(entry)
        target = message.target_run_id
        local = port._control.find_snapshot(target)
        reads, callback = _inbox_reads(entry)
        passive_callback = callback is not None and (local is None or local.cleanup_settled)
        facts = (
            port.read_facts(target, reads)
            if local is not None
            else port.read_inbox_facts(target, reads)
        )
        status: Literal["applied", "rejected"] = "applied"
        outbox: tuple[storage.RunOutboxMessage, ...] = ()
        if callback is not None:
            if not _admit_operation_callback(facts, callback, retired=passive_callback):
                status = "rejected"
                changes = RunChanges((), entry.created_at)
            else:
                changes = callback
        elif message.kind == "child_terminal":
            try:
                changes = terminal_input(facts, message)
            except DeliveryRejected:
                status = "rejected"
                changes = RunChanges((), entry.created_at)
        else:
            original = from_json_dict(message.payload, RunInput)
            if original.kind != message.kind or original.target_run_id != target:
                raise ValueError("Inbox envelope and Run input differ.")
            try:
                changes = receive_input(
                    facts,
                    original,
                    unavailable=local is not None
                    and (local.closing or local.ending_requested or local.terminal is not None),
                )
            except DeliveryRejected as error:
                changes = RunChanges((), entry.created_at)
                status = "rejected"
                if original.kind != "delivery_rejected":
                    outbox = (rejection(original, str(error)),)
        disposition = storage.RunInboxUpdate(entry.seq, status)
        # The validated original identifies its owning group. Request these exact
        # associations together on the next revision-guarded canonical read.
        related = planning_run_reads(changes, facts.header.planning_input_revision)
        if changes.changes and (callback is not None or message.kind == "child_terminal"):
            expanded = expand_run_reads(facts, changes)
            if message.kind == "child_terminal":
                expanded = replace(expanded, related_group_ids=expanded.group_ids)
            related = merge_reads(related, expanded)
        if local is not None and not passive_callback:
            result = port._apply(
                target,
                changes,
                expected_revision=facts.revision,
                capture=False,
                additional_reads=related,
                outbox=outbox,
                inbox_update=disposition,
                loaded_facts=facts,
            )
            if not isinstance(result.receipt, RunMutationResult):
                raise TypeError("Inbox mutation does not have a Run receipt.")
            if status == "applied":
                self._remember_approval(message)
            return result.receipt
        detached = port.apply_detached(
            facts, changes, related, inbox_update=disposition, outbox=outbox
        )
        return detached if passive_callback and detached.operation_changes else None

    def _remember_approval(self, message: storage.RunInboxMessage) -> None:
        if message.kind != "operation_update" or message.payload.get("kind") != "approval":
            return
        operation_id = message.payload["operation_id"]
        key = callback_key(message.kind, message.payload)
        if isinstance(operation_id, str) and key == message.idempotency_key:
            self._applied_approvals.put(operation_id, key)


def _inbox_reads(entry: storage.RunInboxEntry) -> tuple[RunReadSet, RunChanges | None]:
    message = entry.message
    if message.kind in {
        "operation_update",
        "device_query_read",
        "device_stop",
        "close_device_stop",
    }:
        callback = operation_callback(entry)
        return required_run_reads(callback), callback
    if message.kind == "child_terminal":
        body = message.payload["update"]
        if not isinstance(body, Mapping) or not isinstance(body["operation_id"], str):
            raise ValueError("Child result needs its original operation identity.")
        return RunReadSet(operation_ids=(body["operation_id"],)), None
    return RunReadSet(), None


def _admit_operation_callback(facts: RunFactSlice, changes: RunChanges, *, retired: bool) -> bool:
    """Reject a conflicting original at its own Inbox sequence instead of poisoning the queue."""
    try:
        if len(changes.changes) != 1:
            if retired or len(changes.changes) != 2:
                return False
            update, witness = changes.changes
            if not isinstance(update, ApplyOperationUpdate) or not isinstance(
                witness, RecordDeviceQueryRead
            ):
                return False
            current = facts.operations[update.update.operation_id]
            if current is None:
                return False
            transition = apply_operation_update(current, update.update)
            return (
                transition.status != "conflict"
                and apply_device_query_read(
                    transition.record,
                    witness.operation,
                    witness.result_digest,
                    source_evidence=witness.source_evidence,
                ).status
                != "conflict"
            )
        (change,) = changes.changes
        if isinstance(change, ApplyOperationUpdate):
            current = facts.operations[change.update.operation_id]
            return (
                current is not None
                and (not retired or allows_retired_device_evidence(current, change.update))
                and apply_operation_update(current, change.update).status != "conflict"
            )
        if isinstance(change, ApplyDeviceStop):
            current = facts.operations[change.operation.operation_id]
            return (
                current is not None
                and (
                    not retired
                    or allows_retired_device_stop(current, change.operation, change.proof)
                )
                and apply_device_stop_evidence(current, change.operation, change.proof).status
                != "conflict"
            )
    except (KeyError, ValueError):
        return False
    return False
