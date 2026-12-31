"""Event-driven delivery of canonical immutable originals and exact receiver ACKs."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import wait
from dataclasses import replace
from threading import Lock, Timer
from time import monotonic
from typing import TYPE_CHECKING, Literal, cast, get_args
from uuid import uuid4

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.harness.session.reporting import (
    ExecutionRecord,
    ExecutionRecordResult,
    ExecutionStatusRecord,
    LifecycleRecord,
)
from lagrange_os.runtime.contracts.close_report import DeviceCleanupReport
from lagrange_os.runtime.contracts.execution import ChildRunRegistration
from lagrange_os.runtime.control.errors import ResourceUseSealed
from lagrange_os.runtime.control.work import WorkAdmissionSealed
from lagrange_os.runtime.execution_records._commits import DeliveryCommits, RetiredHandoff
from lagrange_os.runtime.storage import contracts as storage
from lagrange_os.runtime.storage.budgets import (
    exhausted,
    handoff_update,
    original_with_budget,
    progress_changed,
    report_remaining,
)

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


class RuntimeExecutionReportDelivery:
    """Deliver finite storage batches under the sole Control delivery work owner.

    Storage owns originals, handoff versions and fixed retry budgets. Local
    immutable Runtime originals retain their first birth until persistence;
    unknown commits also retain their exact submitted envelope.
    Provider calls execute on the actual delivery worker; a caller timing out
    never releases that worker's real resource use.
    """

    def __init__(self, runtime: AgentRuntime, *, high_watermark: int = 128) -> None:
        if not 1 <= high_watermark <= 1024:
            raise ValueError("Execution report high watermark must be between 1 and 1024.")
        receivers = tuple(
            item.registered.manifest.id
            for item in runtime._resolved_extensions
            if item.registered.manifest.type == "execution_records"
        )
        if len(receivers) != 1:
            raise ValueError("Delivery requires the selected execution-record receiver.")
        self._runtime = runtime
        self._receiver_id = receivers[0]
        self._high_watermark = high_watermark
        self._commits = DeliveryCommits(runtime, original_limit=high_watermark)
        self._cleanup_record: LifecycleRecord | None = None
        self._cleanup_saved = False
        self._pump_lock = Lock()
        self._closed = False
        self._retry: dict[tuple[str | None, bool], Timer] = {}
        self._seal_pending: set[str | None] = set()
        self._submitting_retries = 0
        self._gate_lock = Lock()
        self._pending_starts: set[str] = set()
        self._original_cache_lock = Lock()
        self._original_cache: OrderedDict[storage.OriginalRef, storage.OriginalRecord] = (
            OrderedDict()
        )
        self._original_cache_max = 128

    def _evict_cached_originals(self, refs: tuple[storage.OriginalRef, ...]) -> None:
        if not refs:
            return
        with self._original_cache_lock:
            for ref in refs:
                self._original_cache.pop(ref, None)

    def cache_originals(self, originals: tuple[storage.OriginalRecord, ...]) -> None:
        """Cache newly committed immutable originals to avoid redundant ReadOriginal lookups."""
        if not originals:
            return
        with self._original_cache_lock:
            for item in originals:
                if item.receivers:
                    self._original_cache[item.reference] = item
                    self._original_cache.move_to_end(item.reference)
            while len(self._original_cache) > self._original_cache_max:
                self._original_cache.popitem(last=False)

    def store_scene_cleanup(self, devices: tuple[DeviceCleanupReport, ...], *, final: bool) -> bool:
        """Publish device evidence on the original Runtime cleanup stream when it changes."""
        previous = self._cleanup_record
        if previous is not None and not self._cleanup_saved:
            self._cleanup_saved = self._save_cleanup_original(previous)
            if not self._cleanup_saved:
                return False
        identity = self._runtime.runtime_instance_id
        final_id = f"{identity}:cleanup"
        if previous is not None and previous.record_id == final_id:
            return True
        facts = {
            "devices": tuple(to_json_dict(device) for device in devices),
            "pending_operation_ids": (),
            "pending_registration_ids": (),
            "scene_cleanup": {
                "run_tree_closed": True,
                **self._runtime._control.abandoned.scene_facts(),
            }
            if final
            else {},
        }
        sequence = 2 if previous is None else previous.source_sequence + 1
        record_id = final_id
        if not final:
            digest = stable_json_hash(facts)
            if previous is not None and previous.record_id.endswith(f":{digest}"):
                return True
            record_id = f"{identity}:device-cleanup:{sequence}:{digest}"
        record = LifecycleRecord(record_id, identity, None, "cleanup", sequence, now_iso(), facts)
        self._cleanup_record = record
        self._cleanup_saved = False
        self._cleanup_saved = self._save_cleanup_original(record)
        return self._cleanup_saved

    def _save_cleanup_original(self, record: LifecycleRecord) -> bool:
        receipt = self.store_runtime_record(record)
        if receipt.status in {"accepted", "durable", "confirmed"}:
            return True
        ref = storage.OriginalRef(record.record_id, 1)
        with self._runtime._state_port._query_use(None):
            original = self._runtime._storage.read(
                self._scope(None),
                storage.ReadOriginal(ref),
                timeout_s=self._runtime._scene_profile.call_timeout_s,
            ).value
        if not isinstance(original, storage.OriginalRecord) or original.receivers != (
            self._receiver_id,
        ):
            return False
        saved = original.payload
        # A reopened Runtime must reuse the original cleanup timestamp, never its new clock.
        if isinstance(saved, LifecycleRecord) and saved == replace(
            record, created_at=saved.created_at
        ):
            self._cleanup_record = saved
            return True
        return False

    def retry_runtime_registration(self) -> None:
        """Revisit the persisted registration through its original start owner."""
        self._schedule_retry(None, 0.5)

    def retry_registration(self, run_id: str, delay: float) -> None:
        """Reconcile an issued Run registration on its original start worker."""
        self._schedule_retry(run_id, delay, registration=True)

    def _schedule_report_retry(self, run_id: str | None, delay: float) -> None:
        if not self._commits.ack_retry_exhausted(run_id):
            self._schedule_retry(run_id, delay)

    def _schedule_retry(
        self, run_id: str | None, delay: float, *, registration: bool = False
    ) -> None:
        # Report delivery and registration have independent wakeups.
        key = (run_id, registration)

        def retry() -> None:
            with self._pump_lock:
                if self._retry.pop(key, None) is not timer or self._closed:
                    return
                self._submitting_retries += 1
            try:
                if registration:
                    assert run_id is not None
                    self._runtime._resume_start(run_id)
                else:
                    self._submit_retry(run_id)
            except WorkAdmissionSealed:
                return
            finally:
                with self._pump_lock:
                    self._submitting_retries -= 1
                    drained = self._closed and not self._submitting_retries
                if drained:
                    from lagrange_os.runtime.runs.cleanup import resume_run_cleanup

                    resume_run_cleanup(self._runtime, self._runtime.runtime_instance_id)

        with self._pump_lock:
            if self._closed or key in self._retry:
                return
            timer = Timer(delay, retry)
            timer.daemon = True
            self._retry[key] = timer
            timer.start()

    def _submit_retry(self, run_id: str | None) -> None:
        runtime = self._runtime
        runtime._work.submit("delivery", run_id or runtime.runtime_instance_id)
        if run_id is not None:
            return
        registration = getattr(runtime, "_runtime_registration_result", None)
        if runtime._pending_runtime_commit is not None or (
            registration is not None and registration.status == "pending"
        ):
            runtime._work.submit("start", runtime.runtime_instance_id)

    def notify(self, run_id: str | None = None) -> None:
        """Schedule one bounded delivery pass for this scope."""
        self._submit_delivery(run_id)

    def _submit_delivery(
        self,
        run_id: str | None,
        *,
        defer_on_full: bool = True,
    ) -> None:
        """Submit the scope's one delivery pass."""
        with self._pump_lock:
            if self._closed:
                return
        try:
            self._runtime._work.submit("delivery", run_id or self._runtime.runtime_instance_id)
        except WorkAdmissionSealed:
            with self._pump_lock:
                self._seal_pending.discard(run_id)
            return
        except BufferError:
            # Keep the scope for the close path and retry after capacity frees.
            with self._pump_lock:
                self._seal_pending.add(run_id)
            if not defer_on_full:
                raise
            self._schedule_report_retry(run_id, 0.05)
            return
        with self._pump_lock:
            self._seal_pending.discard(run_id)

    def retired_unresolved_handoffs(self) -> tuple[RetiredHandoff, ...]:
        """Read bounded audit records of expired handoff commits retired during sealing."""
        return self._commits.retired_unresolved()

    def _retire_exhausted_for_seal(self) -> None:
        for candidate, result in self._commits.retire_exhausted(all_scopes=True):
            scope_run_id = candidate.request.scope.run_id
            if result.status == "committed":
                self._notify_pending_gates(scope_run_id)
            else:
                self._discard_pending_gates(scope_run_id)

    def _discard_pending_gates(self, run_id: str | None) -> None:
        if run_id is None:
            return
        with self._gate_lock:
            self._pending_starts.discard(run_id)

    def _flush_seal_pending(self) -> bool:
        with self._pump_lock:
            pending = tuple(self._seal_pending)
        if not pending:
            return False
        submitted = False
        for run_id in pending:
            try:
                self._runtime._work.submit("delivery", run_id or self._runtime.runtime_instance_id)
                submitted = True
            except BufferError:
                continue  # A later close pass retries this scope before sealing the kind.
            except WorkAdmissionSealed:
                pass  # This pump already sealed the kind; no delivery can be admitted.
            with self._pump_lock:
                self._seal_pending.discard(run_id)
        return submitted or bool(self._seal_pending)

    def seal_delivery_pump(self) -> bool:
        """Seal worker admission after canonical backlog drains, before storage can close."""
        self._retire_exhausted_for_seal()
        unconfirmed = self._commits.unconfirmed()
        originals = self._commits.runtime_originals()
        if originals or unconfirmed:
            if originals:
                self._schedule_retry(None, 0.5)
            for scope in {item.request.scope.run_id for item in unconfirmed}:
                self._schedule_report_retry(scope, 0.5)
            return False
        if self._flush_seal_pending():
            return False
        if any(ticket.kind == "delivery" for ticket in self._runtime._control.work.pending()):
            return False
        with self._pump_lock:
            if self._seal_pending:
                return False
            self._closed = True
            for timer in self._retry.values():
                timer.cancel()
            self._retry.clear()
            if self._submitting_retries:
                return False  # An admitted timer can still dispatch original registration work.
        return self._runtime._control.work.seal_kind("delivery")

    def handoff(
        self,
        reference: storage.OriginalRef,
        receiver_id: str | None = None,
        *,
        deadline: Deadline | None = None,
    ) -> storage.HandoffProgress | None:
        """Read exact original/version/receiver progress, including transferred records."""
        deadline = deadline or Deadline(self._runtime._scene_profile.call_timeout_s)
        with self._runtime._state_port._query_use(None):
            result = self._runtime._storage.read(
                self._scope(reference.run_id),
                storage.ReadHandoff(reference, receiver_id or self._receiver_id),
                timeout_s=deadline.remaining(),
            )
        if result.value is not None and not isinstance(result.value, storage.HandoffProgress):
            raise TypeError("Storage returned invalid handoff progress.")
        return result.value

    def receipt(
        self, reference: storage.OriginalRef, receiver_id: str | None = None
    ) -> ExecutionRecordResult | None:
        """Only ``confirmed`` proves the receiver acknowledged this exact original."""
        for candidate in self._commits.unconfirmed():
            if reference in candidate.references or any(
                item.reference == reference
                and item.receiver_id == (receiver_id or self._receiver_id)
                for item in candidate.request.handoffs
            ):
                return ExecutionRecordResult(
                    reference.record_id, "pending", _error("original_commit_pending")
                )
        progress = self.handoff(reference, receiver_id)
        return None if progress is None else _receipt(progress)

    def pending(self, run_id: str | None = None) -> tuple[ExecutionRecordResult, ...]:
        """Return a bounded page of unresolved originals; an empty page proves no backlog."""
        receipts = {item.reference: _receipt(item) for item in self._page(run_id, limit=1024).items}
        for candidate in self._commits.unconfirmed():
            if run_id is not None and candidate.request.scope.run_id != run_id:
                continue
            refs = (
                candidate.references
                or tuple(item.reference for item in candidate.request.handoffs)
                or tuple(item.reference for item in candidate.request.originals)
            )
            for reference in refs:
                receipts[reference] = ExecutionRecordResult(
                    reference.record_id, "pending", _error("original_commit_pending")
                )
        if run_id is None:
            for original in self._commits.runtime_originals():
                receipts[original.reference] = ExecutionRecordResult(
                    original.reference.record_id, "pending", _error("original_commit_pending")
                )
        return tuple(receipts.values())

    def is_running(self) -> bool:
        """Read Control work and original unconfirmed I/O, including a retired Run scope."""
        with self._pump_lock:
            local = bool(self._seal_pending)
        return (
            local
            or bool(self._commits.unconfirmed())
            or any(ticket.kind == "delivery" for ticket in self._runtime._control.work.pending())
        )

    def has_local_pending(self) -> bool:
        """Report local unsaved or unconfirmed delivery work without storage I/O."""
        with self._pump_lock:
            local = bool(self._seal_pending)
        return local or bool(self._commits.unconfirmed() or self._commits.runtime_originals())

    def prepare_business(self) -> bool:
        """Bound local unconfirmed I/O independently of the durable report backlog."""
        references: set[storage.OriginalRef] = set()
        for candidate in self._commits.unconfirmed():
            references.update(candidate.references)
            references.update(item.reference for item in candidate.request.handoffs)
            references.update(item.reference for item in candidate.request.originals)
        references.update(item.reference for item in self._commits.runtime_originals())
        return len(references) < self._high_watermark

    def wait_for_capacity(self, run_id: str) -> None:
        """Retain a non-ready wait before rechecking capacity, so an early ACK cannot be lost."""
        current = self._runtime._state_port.read_control(run_id)
        self._runtime._control.notify(
            run_id, current.planning_input_revision, purpose="report_capacity"
        )
        if self.prepare_business():
            self._wake_capacity(checked=True)
        else:
            # Retain the actual capacity wait as an immediate Runtime-scope event;
            # a coalescing window could otherwise drop the only recheck.
            self._submit_delivery(None)

    def drain(self, timeout_s: float) -> None:
        """Notify and wait current owners within one budget, without synchronous storage I/O."""
        if timeout_s < 0:
            raise ValueError("Execution report drain timeout must be nonnegative.")
        deadline = monotonic() + timeout_s
        scopes = dict.fromkeys((None, *self._runtime._control.run_ids()))
        scopes.update(
            (candidate.request.scope.run_id, None) for candidate in self._commits.unconfirmed()
        )
        for run_id in scopes:
            try:
                self._submit_delivery(run_id, defer_on_full=False)
            except BufferError:
                # Already admitted owners retain their events; Runtime's event also
                # discovers canonical scope backlog. A later drain may notify again.
                break
        owners = tuple(
            ticket.completion
            for ticket in self._runtime._control.work.pending()
            if ticket.kind == "delivery"
        )
        if owners and timeout_s:
            wait(owners, timeout=max(0.0, deadline - monotonic()))

    def advance(self, scope_id: str) -> None:
        """Process one finite batch; unconfirmed calls never trigger a periodic retry."""
        try:
            self._advance_records(scope_id)
        except ResourceUseSealed as error:
            # Storage can close only after its originals and actual users have
            # settled. A queued wake carries no new original and cannot reopen
            # that provider. Unknown submissions still retain their owner.
            if (
                self._runtime._storage_resource_id not in error.resource_ids
                or self._commits.unconfirmed()
            ):
                raise

    def _advance_records(self, scope_id: str) -> None:
        """Resolve original commits and deliver their finite canonical page."""
        run_id = None if scope_id == self._runtime.runtime_instance_id else scope_id
        deadline = Deadline(self._runtime._scene_profile.call_timeout_s)
        if run_id is None:
            self._commits.resolve(None, facts=True, deadline=deadline)
            if any(candidate.phase == "runtime" for candidate in self._commits.unconfirmed()):
                self._schedule_retry(None, 0.5)
                return
            for original in self._commits.runtime_originals():
                self._store_runtime_original(original, deadline)
                if self._runtime._pending_runtime_commit is not None:
                    self._schedule_retry(None, 0.5)
                    return
        if not self._resolve_handoffs(run_id, deadline):
            self._schedule_report_retry(run_id, 0.5)
            return
        if self._retired_during_close(run_id):
            return
        page = self._page(run_id, limit=min(self._high_watermark, 128), deadline=deadline)
        if run_id is not None and page.items:
            head = page.items[0]
            if head.reference.record_id == "registration-request":
                self._deliver_registration(run_id, head, deadline)
                return
        self._deliver_page(page, run_id, deadline)

    def _deliver_registration(
        self, run_id: str, head: storage.HandoffProgress, deadline: Deadline
    ) -> None:
        """Keep reports behind the immutable child request until its receipt is saved."""
        from lagrange_os.runtime.runs.registration import deliver_child_registration

        request = self._original(head.reference, deadline=deadline).payload
        if not isinstance(request, ChildRunRegistration):
            return  # Root registration belongs to the original Start.
        failure = _error("registration_pending")
        try:
            complete = deliver_child_registration(self._runtime, request, head, deadline)
        except ResourceUseSealed:
            raise
        except Exception:
            complete = False
            failure = _error("registration_unconfirmed")
        if complete:
            self._evict_cached_originals((head.reference,))
            self._submit_delivery(run_id)
            return
        pending = handoff_update(head, "pending", failure)
        if progress_changed(head, pending):
            self._write_handoffs(
                run_id,
                (pending,),
                None,
                (),
                deadline=Deadline(self._runtime._scene_profile.call_timeout_s),
            )
        self._schedule_report_retry(run_id, 0.5 * 2 ** min(head.attempts, 3))

    def _deliver_page(
        self, page: storage.PendingRecordsPage, run_id: str | None, deadline: Deadline
    ) -> None:
        """Deliver one ordered shard page, then commit one watermark for its closed prefix."""
        updates: list[storage.HandoffUpdate] = []
        closed_through: int | None = None
        closed_refs: list[storage.OriginalRef] = []
        confirmed_refs: list[storage.OriginalRef] = []
        running_reply = False
        save_window: Deadline | None = None
        blocked_progress: storage.HandoffProgress | None = None
        page_exhausted = False
        transferred = False
        if run_id is None:
            for target in dict.fromkeys(item.reference.run_id for item in page.items):
                if target is not None:
                    self._submit_delivery(target)
        for progress in page.items:
            if progress.reference.run_id != run_id:
                if run_id is None:
                    continue
                break
            if self._retired_during_close(progress.reference.run_id):
                if run_id is not None:
                    break
                continue
            try:
                timeout_s = deadline.remaining()
            except TimeoutError:
                page_exhausted = True
                break  # The page's own budget is spent; the next pass resumes here.
            try:
                item_deadline = Deadline(report_remaining(progress, timeout_s=timeout_s))
            except TimeoutError:
                updates.append(terminal_update(progress, "budget_exhausted"))
                closed_through = progress.sequence
                closed_refs.append(progress.reference)
                continue
            payload = self._original(progress.reference, deadline=item_deadline).payload
            if type(payload) not in get_args(ExecutionRecord):
                # Registration originals are closed by their own reply owner; a
                # later record cannot pass an unclosed head of this shard.
                blocked_progress = progress
                break
            if exhausted(progress):
                updates.append(terminal_update(progress, "budget_exhausted"))
                closed_through = progress.sequence
                closed_refs.append(progress.reference)
                continue
            record = cast(ExecutionRecord, payload)
            delivered = self._call_receiver(progress, record, item_deadline)
            if delivered is None:
                pending = handoff_update(progress, "pending", _error("receiver_unconfirmed"))
                if progress_changed(progress, pending):
                    updates.append(pending)
                blocked_progress = progress
                break
            result, save_window = delivered
            if result.status in {"confirmed", "durable"}:
                if result.status == "durable":
                    updates.append(handoff_update(progress, result.status, result.error))
                else:
                    confirmed_refs.append(progress.reference)
                    running_reply |= _is_running(record)
                closed_through = progress.sequence
                closed_refs.append(progress.reference)
                transferred = transferred or result.responsibility_transferred
                continue
            if result.status == "rejected":
                updates.append(terminal_update(progress, "receiver_rejected", result.error))
                closed_through = progress.sequence
                closed_refs.append(progress.reference)
                running_reply |= _is_running(record)
                blocked_progress = progress
                break
            # Accepted or pending: the receiver has not taken responsibility yet.
            pending = handoff_update(progress, result.status, result.error)
            if progress_changed(progress, pending):
                updates.append(pending)
            blocked_progress = progress
            break
        ack = (
            storage.HandoffAck(
                run_id, self._receiver_id, closed_through, references=tuple(confirmed_refs)
            )
            if closed_through is not None
            else None
        )
        commit_ok = True
        if updates or ack is not None:
            committed = self._write_handoffs(
                run_id,
                tuple(updates),
                ack,
                tuple(closed_refs),
                # A single ordered prefix has one save window, starting when
                # the final receiver returns. Earlier calls do not time it out.
                deadline=save_window or Deadline(self._runtime._scene_profile.call_timeout_s),
            )
            if committed.status == "committed":
                if not self._retired_during_close(run_id):
                    transferred = transferred or ack is not None
                    if running_reply and run_id is not None:
                        self._wake_root(run_id)
            else:
                commit_ok = False
                # The same receiver call will be replayed at least once; the
                # receiver is idempotent on record identity. Gates wait for the
                # retained commit's actual resolution.
                if running_reply and run_id is not None:
                    with self._gate_lock:
                        self._pending_starts.add(run_id)
                self._schedule_report_retry(run_id, 0.5)
        if blocked_progress is not None and not exhausted(blocked_progress):
            try:
                remaining = report_remaining(blocked_progress, timeout_s=4.0)
            except TimeoutError:
                pass  # The delivery recovery service takes over this persisted original.
            else:
                self._schedule_report_retry(
                    run_id, min(remaining, 0.5 * 2 ** min(blocked_progress.attempts, 3))
                )
        if not self._retired_during_close(run_id):
            if transferred:
                self._wake_capacity()
            if (
                commit_ok
                and blocked_progress is None
                and (page_exhausted or (transferred and page.next_cursor is not None))
            ):
                self._submit_delivery(run_id)

    def _retired_during_close(self, run_id: str | None) -> bool:
        """Leave persisted reports of a retired Run for delivery recovery during shutdown."""
        control = self._runtime._control
        return run_id is not None and control.is_closing and control.find_snapshot(run_id) is None

    def store_runtime_record(self, record: LifecycleRecord) -> ExecutionRecordResult:
        """Store a caller-fixed Runtime original; never synthesize lifecycle facts from views."""
        if (
            record.run_id is not None
            or record.runtime_instance_id != self._runtime.runtime_instance_id
        ):
            raise ValueError("Runtime lifecycle record belongs to another scope.")
        candidate = original_with_budget(
            storage.OriginalRecord(
                storage.OriginalRef(record.record_id, 1), record, (self._receiver_id,)
            ),
            started_at=now_iso(),
            timeout_s=self._runtime._scene_profile.recovery_timeout_s,
            attempt_limit=self._runtime._scene_profile.max_control_calls,
        )
        try:
            original = self._commits.retain_runtime_original(candidate)
        except BufferError:
            return ExecutionRecordResult(record.record_id, "pending", _error("capacity_exhausted"))
        if not _same_report(original, candidate):
            return ExecutionRecordResult(record.record_id, "rejected", _error("identity_conflict"))
        deadline = Deadline(self._runtime._scene_profile.call_timeout_s)
        self._commits.resolve(None, facts=True, deadline=deadline)
        already_unconfirmed = any(
            candidate.phase == "runtime" for candidate in self._commits.unconfirmed()
        )
        result = self._store_runtime_original(original, deadline)
        if (
            result.status == "pending"
            and self._commits.runtime_originals()
            and self._runtime._pending_runtime_commit is None
            and not already_unconfirmed
            and (
                result.error is None
                or result.error.code != "runtime.execution_report.budget_exhausted"
            )
        ):
            self.notify()
        return result

    def _store_runtime_original(
        self, original: storage.OriginalRecord, deadline: Deadline
    ) -> ExecutionRecordResult:
        reference = original.reference
        record_id = reference.record_id
        with self._runtime._state_port._query_use(None):
            previous = self._runtime._storage.read(
                self._scope(None), storage.ReadOriginal(reference), timeout_s=deadline.remaining()
            ).value
            if previous is not None:
                self._commits.discard_runtime_original(reference)
                if not isinstance(previous, storage.OriginalRecord) or not _same_report(
                    previous, original
                ):
                    return ExecutionRecordResult(record_id, "rejected", _error("identity_conflict"))
                if previous.receivers and previous.started_at is None:
                    return ExecutionRecordResult(
                        record_id, "pending", _error("invalid_original_budget")
                    )
                progress = self.handoff(reference, deadline=deadline)
                return (
                    _receipt(progress)
                    if progress is not None
                    else ExecutionRecordResult(record_id, "accepted")
                )
            if self._runtime._pending_runtime_commit is not None:
                return ExecutionRecordResult(
                    record_id, "pending", _error("original_commit_pending")
                )
            current = self._runtime._storage.read(
                self._scope(None), storage.ReadRuntime(), timeout_s=deadline.remaining()
            )
        if self._runtime._pending_runtime_commit is not None:
            return ExecutionRecordResult(record_id, "pending", _error("original_commit_pending"))
        if current.revision is None:
            raise ValueError("Runtime facts must be adopted before lifecycle originals.")
        request = storage.StorageCommit(
            f"delivery:runtime:{uuid4().hex}",
            self._scope(None),
            (storage.ExpectedRevision(None, current.revision),),
            originals=(original,),
        )
        result = self._commits.submit(request, "runtime", deadline=deadline)
        if result.status == "committed":
            self.notify()
            return ExecutionRecordResult(record_id, "accepted")
        self._schedule_retry(None, 0.5)
        return ExecutionRecordResult(record_id, "pending", _error("original_commit_pending"))

    def _resolve_handoffs(self, run_id: str | None, deadline: Deadline) -> bool:
        """Resolve sealed watermark/terminal commits and notify their proven gates."""
        should_wake = False
        for _, result in self._commits.resolve(run_id, deadline=deadline):
            if result.status == "unknown":
                return False
            if result.reason == "ack_save_deadline_expired":
                self._discard_pending_gates(run_id)
                continue
            if result.status != "committed" and result.reason != "already_transferred":
                continue
            if result.status == "committed":
                should_wake = True
            self._notify_pending_gates(run_id)
        if should_wake:
            self._wake_capacity()
        return not any(
            candidate.phase != "runtime" and candidate.request.scope.run_id == run_id
            for candidate in self._commits.unconfirmed()
        )

    def _notify_pending_gates(self, run_id: str | None) -> None:
        """Resume only the original root after its running ACK is durable."""
        if run_id is None:
            return
        with self._gate_lock:
            if run_id not in self._pending_starts:
                return
            self._pending_starts.remove(run_id)
        self._wake_root(run_id)

    def _call_receiver(
        self, progress: storage.HandoffProgress, record: ExecutionRecord, deadline: Deadline
    ) -> tuple[ExecutionRecordResult, Deadline] | None:
        """Invoke the one receiver within the original's persisted delivery budget."""
        try:
            timeout_s = report_remaining(progress, timeout_s=deadline.remaining())
        except TimeoutError:
            return None
        runtime = self._runtime
        ids = runtime._extension_resources.resource_ids(
            runtime._runtime_resource_owner, self._receiver_id
        )
        use = runtime._control.resources.acquire_resources(ids)
        try:
            try:
                result = runtime._execution_records.record_execution(record, timeout_s=timeout_s)
            except Exception:
                result = ExecutionRecordResult(
                    record.record_id, "pending", _error("receiver_unconfirmed")
                )
            if (
                not isinstance(result, ExecutionRecordResult)
                or result.record_id != record.record_id
            ):
                result = ExecutionRecordResult(
                    record.record_id, "pending", _error("invalid_receiver_receipt")
                )
            # The real return earns its one bounded save window; authority
            # processing inside it spends, never renews, that window.
            save_window = Deadline(runtime._scene_profile.call_timeout_s)
            self._invalidate_authority(progress.reference.run_id, result.error)
            if result.responsibility_transferred:
                self._evict_cached_originals((progress.reference,))
            return result, save_window
        finally:
            runtime._control.resources.release_resources(use)

    def _wake_root(self, run_id: str) -> None:
        local = self._runtime._control.find_snapshot(run_id)
        if local is not None and local.root_run_id == run_id:
            self._runtime._resume_start(run_id)

    def _invalidate_authority(self, run_id: str | None, error: StructuredError | None) -> None:
        if (
            run_id is None
            or error is None
            or error.code
            not in {
                "execution.fenced",
                "execution.run_ancestor_terminal",
                "execution.run_terminal",
            }
        ):
            return
        from lagrange_os.runtime.runs.cancellation import handle_run_authority_invalidated

        local = self._runtime._control.find_snapshot(run_id)
        if local is None:
            return
        handle_run_authority_invalidated(
            self._runtime, run_id=run_id, owning_root_run_id=local.root_run_id, error=error
        )

    def _write_handoffs(
        self,
        run_id: str | None,
        updates: tuple[storage.HandoffUpdate, ...],
        ack: storage.HandoffAck | None,
        references: tuple[storage.OriginalRef, ...],
        *,
        deadline: Deadline,
    ) -> storage.StorageCommitResult:
        request = storage.StorageCommit(
            f"delivery:handoff:{uuid4().hex}",
            self._scope(run_id),
            (),
            handoffs=updates,
            handoff_acks=(ack,) if ack is not None else (),
        )
        return self._commits.submit(request, "handoff", deadline=deadline, references=references)

    def _page(
        self, run_id: str | None, *, limit: int, deadline: Deadline | None = None
    ) -> storage.PendingRecordsPage:
        deadline = deadline or Deadline(self._runtime._scene_profile.call_timeout_s)
        with self._runtime._state_port._query_use(None):
            return self._runtime._storage.list_pending_records(
                self._scope(run_id), self._receiver_id, limit=limit, timeout_s=deadline.remaining()
            )

    def _original(
        self, reference: storage.OriginalRef, *, deadline: Deadline | None = None
    ) -> storage.OriginalRecord:
        with self._original_cache_lock:
            cached = self._original_cache.get(reference)
            if cached is not None:
                self._original_cache.move_to_end(reference)
                return cached
        deadline = deadline or Deadline(self._runtime._scene_profile.call_timeout_s)
        with self._runtime._state_port._query_use(None):
            value = self._runtime._storage.read(
                self._scope(reference.run_id),
                storage.ReadOriginal(reference),
                timeout_s=deadline.remaining(),
            ).value
        if not isinstance(value, storage.OriginalRecord) or value.reference != reference:
            raise ValueError("Pending handoff has no exact canonical original.")
        with self._original_cache_lock:
            self._original_cache[reference] = value
            self._original_cache.move_to_end(reference)
            while len(self._original_cache) > self._original_cache_max:
                self._original_cache.popitem(last=False)
        return value

    def _scope(self, run_id: str | None) -> storage.StorageScope:
        return storage.StorageScope(self._runtime.runtime_instance_id, run_id)

    def _wake_capacity(self, *, checked: bool = False) -> None:
        waiters = [
            run_id
            for run_id in self._runtime._control.run_ids()
            if (local := self._runtime._control.find_snapshot(run_id)) is not None
            and not local.blocked
            and not local.closing
            and local.terminal is None
            and local.execution_admitted
            and local.notification_tokens
        ]
        if not waiters:
            return
        if not checked and not self.prepare_business():
            return
        for run_id in waiters:
            self._runtime._dispatcher._submit_followup(run_id)


def _is_running(record: ExecutionRecord) -> bool:
    return isinstance(record, ExecutionStatusRecord) and record.status == "running"


def _receipt(progress: storage.HandoffProgress) -> ExecutionRecordResult:
    """Project durable status, deriving confirmed/durable from the shard watermark."""
    error = progress.error
    status: Literal["accepted", "durable", "confirmed", "pending", "rejected"]
    if progress.terminal_reason == "receiver_rejected" or progress.status == "rejected":
        status = "rejected"
        if error is None:
            error = _error("receiver_rejected")
    elif progress.terminal_reason == "budget_exhausted":
        status = "pending"
        error = _error("budget_exhausted")
    elif progress.acked:
        status = "durable" if progress.status == "durable" else "confirmed"
        error = None
    elif progress.status == "unknown":
        status = "pending"
    else:
        status = progress.status
    return ExecutionRecordResult(progress.reference.record_id, status, error)


def terminal_update(
    progress: storage.HandoffProgress,
    reason: storage.TerminalReason,
    error: StructuredError | None = None,
) -> storage.HandoffUpdate:
    """Close delivery under the original budget without turning uncertainty into an ACK."""
    attempted = reason == "receiver_rejected"
    return handoff_update(
        progress,
        "rejected" if attempted else progress.status,
        error or _error(reason),
        attempted=attempted,
        terminal_reason=reason,
    )


def _error(reason: str) -> StructuredError:
    return StructuredError(
        f"runtime.execution_report.{reason}",
        "Original execution report remains unconfirmed.",
        source="runtime",
    )


def _same_report(left: storage.OriginalRecord, right: storage.OriginalRecord) -> bool:
    return (
        left.reference == right.reference
        and left.receivers == right.receivers
        and stable_json_hash(to_json_dict(left.payload))
        == stable_json_hash(to_json_dict(right.payload))
    )
