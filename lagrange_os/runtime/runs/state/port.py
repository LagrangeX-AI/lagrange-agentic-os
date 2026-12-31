"""Coordinate pure Run transitions and confirmed provider commits outside RuntimeControl."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import partial
from threading import local
from time import monotonic, sleep
from typing import Literal, NoReturn, TypeVar

from lagrange_os.common.contract_copy import UnsupportedCopyProtocol, copy_contract_input
from lagrange_os.common.deadline import Deadline
from lagrange_os.common.ids import new_global_id
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.serialization import deep_copy_contract_value
from lagrange_os.common.time import parse_iso
from lagrange_os.extensions.contracts import ExtensionSnapshot
from lagrange_os.harness.loop.payloads import WaitPayload
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.session.facts import (
    ApplyAppDeviceEffectInference,
    ApplyDeviceEffectVerification,
    PutProposal,
    RunChanges,
    RunFactChanges,
    RunFactSlice,
    RunReadSet,
    SetRunOutcome,
    expand_run_reads,
    planning_run_reads,
    required_run_reads,
)
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunSpec
from lagrange_os.harness.session.state_port import (
    RunControlSnapshot,
    RunEvidencePending,
    RunMutationResult,
    RunRevisionConflict,
)
from lagrange_os.harness.session.transitions import apply_run_changes
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.contracts.execution import (
    ChildRunRegistrationResult,
    RunRegistrationResult,
)
from lagrange_os.runtime.contracts.run_binding import RunBinding
from lagrange_os.runtime.control import (
    AcceptanceTicket,
    ControlDecisionUnavailable,
    RuntimeControl,
    TerminalTicket,
)
from lagrange_os.runtime.control.run_writes import IdleProof, RetryRunWrite
from lagrange_os.runtime.runs._child_result_write import child_terminal_message
from lagrange_os.runtime.runs._dispatch_intent import dispatch_reads, validate_dispatch
from lagrange_os.runtime.runs.action_candidates import report_reads
from lagrange_os.runtime.runs.spawn import (
    cancel_unclaimed_spawns,
    settle_spawn_writes,
    spawn_message,
)
from lagrange_os.runtime.runs.state._read_cache import (
    facts_cover_reads,
    merge_fact_slices,
    missing_reads,
    project_fact_slice,
)
from lagrange_os.runtime.runs.state.capture import StateCapture
from lagrange_os.runtime.runs.state.communication import (
    prepare_communication,
)
from lagrange_os.runtime.runs.state.diagnostics import publish_wake_consumption
from lagrange_os.runtime.runs.state.originals import mutation_originals, registration_originals
from lagrange_os.runtime.runs.state.reads import RunStateQueries
from lagrange_os.runtime.runs.state.submission import (
    PendingApprovalCommit,
    PreparedCommit,
    merge_reads,
)
from lagrange_os.runtime.storage import contracts as storage
from lagrange_os.runtime.storage.budgets import original_with_budget

_LOGGER = get_structured_logger("lagrange_os.runtime.runs.state")
_T = TypeVar("_T")
_MAX_RESOLVE_WRITE_ATTEMPTS = 32


def _copy_input(value: _T) -> _T:
    try:
        return copy_contract_input(value)
    except UnsupportedCopyProtocol as error:
        raise RuntimeContractError("runtime.state.unsupported_copy_protocol", str(error)) from error


def _receipt_matches_revisions(
    request: storage.StorageCommit, receipt: storage.StorageReceipt
) -> bool:
    """Validate the complete CAS vector before publishing its first scope."""
    observed = {item.run_id: item.revision for item in receipt.revisions}
    if len(observed) != len(receipt.revisions) or observed.keys() != {
        expected.run_id for expected in request.expected_revisions
    }:
        return False
    advances: set[str | None] = set()
    for registration in request.registrations:
        advances.add(registration.header.run_id)
        if registration.header.parent_run_id is None:
            advances.add(None)
    handoff_only = not (
        request.run_writes
        or request.registrations
        or request.runtime_facts
        or request.originals
        or request.bindings
    )
    for expected in request.expected_revisions:
        revision = observed[expected.run_id]
        if revision is not None and type(revision) is not int:
            return False
        if revision == expected.revision:
            if expected.run_id in advances:
                return False
        elif (
            not receipt.changed
            or handoff_only
            or revision != (0 if expected.revision is None else expected.revision + 1)
        ):
            return False
    return True


def _log_notification_failure(
    message: str,
    run_id: str | None,
    error: Exception,
    *,
    commit_id: str | None = None,
    input_revision: int | None = None,
) -> None:
    """Diagnostics cannot change an already settled original input or its receipt."""
    try:
        _LOGGER.error(
            message,
            extra=structured_log_extra(
                run_id=run_id,
                commit_id=commit_id,
                input_revision=input_revision,
                error_type=type(error).__name__,
            ),
        )
    except Exception:
        return


@dataclass(frozen=True)
class ResolvedRunCommit:
    """Confirmed original result, including its exact capture when one was requested."""

    receipt: RunMutationResult | storage.StorageReceipt
    capture: StateCapture | None = None
    after_facts: RunFactSlice | None = None


class RunStatePortImpl(RunStateQueries):
    """Prepare and confirm each Run mutation inside its serial writer."""

    def __init__(
        self,
        storage: storage.StorageView,
        runtime_instance_id: str,
        control: RuntimeControl,
        *,
        storage_resource_id: str,
        diagnostics: RuntimeDiagnostics | None = None,
        record_receivers: tuple[str, ...] = (),
        call_timeout_s: float = 30.0,
        report_timeout_s: float = 60.0,
        report_attempt_limit: int = 64,
        on_outbox_ready: Callable[[], None] | None = None,
        on_inbox_commit: Callable[[RunMutationResult], None] | None = None,
        on_reports_ready: Callable[[str], None] | None = None,
        on_peer_input: Callable[[str], None] | None = None,
        on_cleanup_ready: Callable[[str], None] | None = None,
        on_input_settled: Callable[[str | None], None] | None = None,
        on_originals_committed: Callable[[tuple[storage.OriginalRecord, ...]], None] | None = None,
    ) -> None:
        super().__init__(
            storage,
            runtime_instance_id,
            control,
            storage_resource_id,
            on_cleanup_ready=on_cleanup_ready,
            call_timeout_s=call_timeout_s,
            diagnostics=diagnostics,
        )
        if control.runtime_id != runtime_instance_id:
            raise ValueError("Storage coordinator and RuntimeControl identity differ.")
        if len(set(record_receivers)) != len(record_receivers) or any(
            not item.strip() for item in record_receivers
        ):
            raise ValueError("Report receiver identities must be unique and nonempty.")
        self._record_receivers = record_receivers
        Deadline(report_timeout_s)
        if type(report_attempt_limit) is not int or report_attempt_limit < 1:
            raise ValueError("Original report attempt limit must be positive.")
        self._report_timeout_s = report_timeout_s
        self._report_attempt_limit = report_attempt_limit
        self._writer = control.new_run_writer(self._notify_input_settled)
        self._on_outbox_ready = on_outbox_ready
        self._on_inbox_commit = on_inbox_commit
        self._on_reports_ready = on_reports_ready
        self._on_peer_input = on_peer_input
        self._on_input_settled = on_input_settled
        self._on_originals_committed = on_originals_committed
        self._writer_seed = local()
        self._last_physical_facts = local()

    def _lane_idle_stamp(self, run_id: str) -> int | None:
        return self._writer.lane_idle_stamp(run_id)

    @contextmanager
    def progression_read_scope(self, run_id: str) -> Iterator[None]:
        """Cache same-stamp facts on the current progression thread for ``run_id``."""
        with self._progression_cache.scope(run_id):
            yield

    def invalidate_read_cache(self, run_id: str) -> None:
        """Drop any thread-local progression fact cache entry for ``run_id``."""
        self._progression_cache.invalidate(run_id)

    def _peek_progression_seed(self, run_id: str) -> tuple[RunFactSlice | None, int | None]:
        if not self._progression_cache.active_for(run_id):
            return None, None
        stamp = self._writer.lane_idle_stamp(run_id)
        if stamp is None:
            self._progression_cache.invalidate(run_id)
            return None, None
        key = self._control_cache_key(run_id)
        facts = self._progression_cache.get(run_id, stamp, key)
        return (facts, stamp) if facts is not None else (None, None)

    def append_inbox(self, message: storage.RunInboxMessage) -> storage.RunInboxEntry:
        """Append the original and signal the consumer after leaving the storage boundary."""
        target = message.target_run_id
        try:
            lane = None if target == self._runtime_instance_id else target
            with self._writer.appending(lane), self._query_use(target):
                return self._storage.append_run_inbox(
                    self._scope(target), message, timeout_s=self._call_timeout_s
                )
        finally:
            self._notify_outbox_ready(target)

    def _read_physical_pairs(
        self,
        scopes: tuple[str, ...],
        lanes: tuple[str | None, ...],
        deadline: Deadline,
        run_query: storage.ReadRunFacts,
    ) -> list[tuple[str, str | None, storage.StorageReadResult, storage.StorageReadResult]] | None:
        read_many = getattr(self._storage, "read_many_authoritative", None) or getattr(
            self._storage, "read_many", None
        )
        if callable(read_many) and scopes:
            calls: list[tuple[storage.StorageScope, storage.StorageQuery]] = []
            for scope, lane in zip(scopes, lanes, strict=True):
                calls.append((self._scope(scope), storage.ReadRunInbox(limit=1)))
                calls.append(
                    (
                        self._scope(lane),
                        storage.ReadRuntime() if lane is None else run_query,
                    )
                )
            with ExitStack() as stack:
                for used_scope in dict.fromkeys((*scopes, *lanes)):
                    stack.enter_context(self._query_use(used_scope))
                batch = read_many(calls, timeout_s=deadline.remaining())
            return [
                (scope, lane, batch[2 * idx], batch[2 * idx + 1])
                for idx, (scope, lane) in enumerate(zip(scopes, lanes, strict=True))
            ]
        read_auth = getattr(self._storage, "read_authoritative", None)
        paired = []
        for scope, lane in zip(scopes, lanes, strict=True):
            inbox_res = self._read_physical_single(
                scope, storage.ReadRunInbox(limit=1), deadline, read_auth
            )
            if inbox_res.value:
                return None
            query = storage.ReadRuntime() if lane is None else run_query
            fact_res = self._read_physical_single(lane, query, deadline, read_auth)
            paired.append((scope, lane, inbox_res, fact_res))
        return paired

    def _read_physical_single(
        self,
        scope: str | None,
        query: storage.StorageQuery,
        deadline: Deadline,
        read_auth: object,
    ) -> storage.StorageReadResult:
        if callable(read_auth):
            with self._query_use(scope):
                return read_auth(self._scope(scope), query, timeout_s=deadline.remaining())
        return self._read(scope, query, deadline=deadline)

    def physical_evidence(
        self,
        scopes: tuple[str, ...],
        *,
        allow_retired: bool = False,
        operation_ids: tuple[str, ...] = (),
    ) -> tuple[IdleProof, tuple[tuple[str, int], ...]] | None:
        """Read requested Operations with the Run revision after writers and Inbox drain."""
        self._last_physical_facts.items = None
        lanes = tuple(None if scope == self._runtime_instance_id else scope for scope in scopes)
        proof = self._writer.idle_proof(lanes, allow_retired=allow_retired)
        if proof is None:
            return None
        run_query = storage.ReadRunFacts(RunReadSet(operation_ids=operation_ids))
        paired = self._read_physical_pairs(scopes, lanes, Deadline(self._call_timeout_s), run_query)
        if paired is None:
            return None
        revisions = []
        observed: dict[str, RunFactSlice] = {}
        for scope, lane, inbox_res, result in paired:
            if inbox_res.value:
                return None
            if result.revision is None:
                return None
            if lane is None:
                if not isinstance(result.value, storage.RuntimeFacts):
                    return None
            elif (
                not isinstance(result.value, RunFactSlice)
                or result.value.header.run_id != lane
                or result.value.revision != result.revision
            ):
                return None
            else:
                local_snapshot = self._control.find_snapshot(lane)
                has_recovery = (
                    local_snapshot.recovery_blocked if local_snapshot is not None else False
                )
                observed[lane] = (
                    result.value
                    if result.value.control.has_recovery == has_recovery
                    else replace(
                        result.value,
                        control=replace(result.value.control, has_recovery=has_recovery),
                    )
                )
            revisions.append((scope, result.revision))
        self._last_physical_facts.items = observed
        return proof, tuple(revisions)

    def consume_last_physical_facts(
        self, run_id: str, *, expected_revision: int
    ) -> RunFactSlice | None:
        """Return and clear the RunFactSlice from this thread's last physical check."""
        items: dict[str, RunFactSlice] | None = getattr(self._last_physical_facts, "items", None)
        self._last_physical_facts.items = None
        if items is None:
            return None
        facts = items.get(run_id)
        return facts if facts is not None and facts.revision == expected_revision else None

    def wait_for_terminal_input(self, run_id: str) -> bool:
        """Resume the ending on actual fact settlement, including a negative disposition."""
        return self._control.calls.wait_for_terminal_input(run_id, self._notify_cleanup_ready)

    def register(
        self, registration: storage.RunRegistration, *, binding: RunBinding | None = None
    ) -> storage.StorageReceipt:
        """Atomically retain original intake, lineage, binding and initial report obligations."""
        # CAS retries share the same intake and the budget of this registration.
        deadline = Deadline(self._call_timeout_s)
        return self._writer.call(
            registration.header.run_id,
            partial(self._register, _copy_input(registration), binding, deadline),
        )

    def _register(
        self, registration: storage.RunRegistration, binding: RunBinding | None, deadline: Deadline
    ) -> storage.StorageReceipt:
        run_id = registration.header.run_id
        registration.header.validate_transition(registration.header, registration.result)
        expected = [storage.ExpectedRevision(run_id, None)]
        # Only a root changes the Runtime registration index. A child owns its own CAS;
        # the backend checks its locked ancestor chain and shared root revocation fence.
        if registration.header.parent_run_id is None:
            runtime = self._read(None, storage.ReadRuntime(), deadline=deadline)
            if runtime.revision is None or not isinstance(runtime.value, storage.RuntimeFacts):
                raise ValueError("Runtime facts must be adopted before registering a Run.")
            if (
                registration.spec is not None
                and registration.spec.idempotency_key in runtime.value.revoked_starts
            ):
                raise storage.StorageError("lineage_conflict", "Original Start is sealed.")
            expected.insert(0, storage.ExpectedRevision(None, runtime.revision))
        request = storage.StorageCommit(
            new_global_id("run_commit"),
            self._scope(run_id),
            tuple(expected),
            registrations=(registration,),
            originals=registration_originals(
                self._runtime_instance_id, registration, self._record_receivers
            ),
            bindings=(binding,) if binding is not None else (),
        )
        request = self._budget_originals(request, registration.created_at, deadline)
        try:
            receipt = self._commit_queue_write(request, deadline)
        except storage.StorageError as error:
            if (
                error.code == "revision_conflict"
                and self._read(run_id, storage.ReadRunRegistration(), deadline=deadline).value
                is None
            ):
                raise RetryRunWrite from error
            raise
        self._registration_cache.put(run_id, registration)
        if registration.spec is not None:
            self._spec_cache.put(run_id, registration.spec)
        self._control.register_run(
            run_id,
            registration.header.parent_run_id,
            stored=True,
            execution_admitted=registration.header.status != "created",
        )
        if registration.delegate is not None:
            self._control.spawns.finish_registration(
                registration.delegate.parent_run_id, run_id, request
            )
        if registration.header.planning_input_revision:
            self._control.notify(run_id, registration.header.planning_input_revision)
        return receipt

    def _commit_queue_write(
        self, request: storage.StorageCommit, deadline: Deadline
    ) -> storage.StorageReceipt:
        """Confirm a writer-owned transaction that needs only an actual storage reference."""
        with self._query_use(request.scope.run_id):
            known = partial(self._known_outcome, request)
            child = request.registrations[0].delegate if request.registrations else None
            if child is not None and not self._control.spawns.begin_registration(
                child.parent_run_id, child.child_run_id, request
            ):
                raise storage.StorageError("lineage_conflict", "Original ancestor closed.")
            result = self._write_outcome(
                partial(self._storage.commit, request, timeout_s=deadline.remaining()), known
            )
            if result.status == "unknown":
                result = self._resolve_write(request, known)
            if child is not None and result.status != "committed":
                self._control.spawns.finish_registration(
                    child.parent_run_id, child.child_run_id, request
                )
            if result.status == "not_committed":
                raise RetryRunWrite
            if (
                result.status == "conflict"
                and result.reason == "revision_conflict"
                and not request.registrations
            ):
                raise RetryRunWrite
            if result.status != "committed":
                raise storage.StorageError(
                    result.reason or "commit_not_applied", "This queue write did not apply."
                )
            assert result.receipt is not None
            if request.originals and self._on_originals_committed is not None:
                self._on_originals_committed(request.originals)
            return result.receipt

    def publish_child_spec(self, run_id: str, spec: RunSpec) -> None:
        """Retain the one actual trusted criteria output before constructing plugins."""
        if not self._writer.owns(run_id):
            self._writer.call(run_id, partial(self.publish_child_spec, run_id, spec))
            return
        deadline = Deadline(self._call_timeout_s)
        original = self.read_registration(run_id, deadline=deadline)
        original.validate_child_spec(spec)
        revision = self.read_facts(run_id, deadline=deadline).revision
        request = storage.StorageCommit(
            new_global_id("child_spec"),
            self._scope(run_id),
            (storage.ExpectedRevision(run_id, revision),),
            originals=(storage.OriginalRecord(storage.OriginalRef("child-spec", 1, run_id), spec),),
        )
        self._commit_queue_write(request, deadline)
        self._spec_cache.put(run_id, spec)

    def read_binding(self, run_id: str, *, deadline: Deadline | None = None) -> RunBinding | None:
        """Read the canonical confirmed external registration association."""
        from lagrange_os.runtime.runs._start_write import read_binding

        return read_binding(self, run_id, deadline=deadline)

    def confirm_registration(
        self,
        result: RunRegistrationResult | ChildRunRegistrationResult,
        *,
        progress: storage.HandoffProgress | None = None,
    ) -> storage.StorageReceipt:
        """Atomically retain the original final registration reply and confirmed binding."""
        from lagrange_os.runtime.runs._start_write import confirm_binding

        return self._writer.call(result.run_id, partial(confirm_binding, self, result, progress))

    def publish_activation(self, snapshot: ExtensionSnapshot, *, occurred_at: str) -> None:
        """Retain the one actual factory output without rerunning construction."""
        from lagrange_os.runtime.runs._start_write import publish_activation

        self._writer.call(
            snapshot.run_id, partial(publish_activation, self, snapshot, occurred_at=occurred_at)
        )

    def apply(
        self, run_id: str, changes: RunChanges, *, expected_revision: int | None = None
    ) -> RunMutationResult:
        """Accept finite intents and return only confirmed storage-backed evidence."""
        resolved = self._apply(run_id, changes, expected_revision=expected_revision, capture=False)
        assert isinstance(resolved.receipt, RunMutationResult)
        return resolved.receipt

    def read_anomaly(self, anomaly_id: str) -> storage.StoredAnomaly | None:
        """Read canonical anomaly evidence; reject an invalid backend payload type."""
        value = self._read(None, storage.ReadAnomaly(anomaly_id)).value
        if value is not None and not isinstance(value, storage.StoredAnomaly):
            raise TypeError("Storage returned invalid anomaly evidence.")
        return value

    def apply_and_capture(
        self,
        run_id: str,
        changes: RunChanges,
        *,
        expected_revision: int | None = None,
        recent_history_limit: int | None = None,
    ) -> tuple[RunMutationResult, StateCapture]:
        """Prepare the exact after-version before CAS; never substitute a later export."""
        resolved = self._apply(
            run_id,
            changes,
            expected_revision=expected_revision,
            capture=True,
            recent_history_limit=recent_history_limit,
        )
        assert isinstance(resolved.receipt, RunMutationResult) and resolved.capture is not None
        return resolved.receipt, resolved.capture

    def apply_progression(
        self, source: RunControlSnapshot, changes: RunChanges, *, capture: bool = False
    ) -> tuple[RunMutationResult, StateCapture | None]:
        """Fence progression and use the planning projection for any captured snapshot."""
        resolved = self._apply(
            source.run_id,
            changes,
            expected_revision=source.state_revision,
            capture=capture,
            recent_history_limit=source.controls.recent_history_limit,
            additional_reads=planning_run_reads(changes, source.planning_input_revision),
            skip_noop=True,
        )
        assert isinstance(resolved.receipt, RunMutationResult)
        return resolved.receipt, resolved.capture

    def apply_admitted_proposal(
        self,
        run_id: str,
        changes: RunChanges,
        *,
        expected_revision: int | None = None,
        handoff: object | None = None,
        retain_handoff_on_conflict: bool = False,
    ) -> RunMutationResult:
        """Commit proposal admission, optionally coalescing a finished computation handoff."""
        if handoff is None:
            return self.apply(run_id, changes, expected_revision=expected_revision)
        if not isinstance(handoff, AcceptanceTicket) or handoff.run_id != run_id:
            raise ValueError("Proposal admission handoff must belong to this Run acceptance.")
        resolved = self._apply(
            run_id,
            changes,
            expected_revision=expected_revision,
            capture=False,
            handoff=(handoff, retain_handoff_on_conflict),
        )
        assert isinstance(resolved.receipt, RunMutationResult)
        return resolved.receipt

    def apply_dispatch(
        self,
        run_id: str,
        changes: RunChanges,
        *,
        intent: storage.DispatchIntent,
        commit_id: str,
        expected_revision: int,
    ) -> RunMutationResult:
        """Fix original invocation intent with its Action/Operation facts before permission
        checks.
        """
        resolved = self._apply(
            run_id,
            changes,
            expected_revision=expected_revision,
            capture=False,
            dispatch=(_copy_input(intent), commit_id),
        )
        assert isinstance(resolved.receipt, RunMutationResult)
        return resolved.receipt

    def register_approval_once(
        self,
        run_id: str,
        changes: RunChanges,
        reservation: Callable[
            [RunFactSlice], AbstractContextManager[tuple[storage.DispatchIntent, str]]
        ],
    ) -> RunMutationResult | None:
        """Bind the caller's reservation and commit one approval on the same writer.

        Only a proven non-write returns None. Keep an unknown receipt with its owner
        before the next job can start, without retrying inside the writer.
        """
        changes = _copy_input(changes)
        reads = required_run_reads(changes)

        def register(seed: RunFactSlice | None) -> ResolvedRunCommit | None:
            facts, _ = self._load_seeded_facts(
                run_id,
                reads,
                expected_revision=None,
                deadline=Deadline(self._call_timeout_s),
                seed_facts=seed,
                detached=False,
            )
            with reservation(facts) as dispatch:
                try:
                    return self._apply_once(
                        run_id,
                        changes,
                        expected_revision=facts.revision,
                        capture=False,
                        dispatch=_copy_input(dispatch),
                        seed_facts=facts,
                    )
                except (RunRevisionConflict, RetryRunWrite):
                    return None

        resolved = self._write_with_facts(run_id, register)
        if resolved is None:
            return None
        assert isinstance(resolved.receipt, RunMutationResult)
        return resolved.receipt

    def retire_approval_once(
        self, run_id: str, changes: RunChanges, acceptance: AcceptanceTicket
    ) -> RunMutationResult | None:
        """Attempt one sealed retirement on its writer, retaining the guard across retries."""
        assert self._writer.owns(run_id) and acceptance.run_id == run_id
        try:
            resolved = self._apply_once(
                run_id,
                _copy_input(changes),
                expected_revision=None,
                capture=False,
                handoff=(acceptance, True),
                skip_noop=True,
            )
        except (RetryRunWrite, RunRevisionConflict):
            return None
        except PendingApprovalCommit:
            raise
        except BaseException:
            if self._control.calls.finish_acceptance(acceptance, disposition="rejected"):
                self._notify_input_settled(run_id)
            raise
        assert isinstance(resolved.receipt, RunMutationResult)
        return resolved.receipt

    def read_computation_input(
        self, run_id: str, kind: str, call_id: str
    ) -> storage.ComputationInput:
        """Read the exact immutable input that justified the original computation call."""
        value = self._read(
            run_id, storage.ReadOriginal(storage.OriginalRef(f"{kind}-input:{call_id}", 1, run_id))
        ).value
        if not isinstance(value, storage.OriginalRecord) or not isinstance(
            value.payload, storage.ComputationInput
        ):
            raise ValueError("Computation requires its confirmed original input.")
        if value.payload.kind != kind or value.payload.call_id != call_id:
            raise ValueError("Computation input identity differs from its receipt.")
        return value.payload

    def apply_invocation_return(
        self,
        run_id: str,
        changes: RunChanges,
        *,
        acceptance: AcceptanceTicket,
        expected_revision: int | None = None,
        skip_noop: bool = False,
    ) -> RunMutationResult:
        """Apply a synchronous original return inside the Run's serial write job."""
        if acceptance.run_id != run_id:
            raise ValueError("Invocation evidence belongs to another Run.")
        try:
            resolved = self._apply(
                run_id,
                changes,
                expected_revision=expected_revision,
                capture=False,
                handoff=(acceptance, True),
                skip_noop=skip_noop,
            )
        except BaseException:
            if self._control.calls.finish_acceptance(acceptance, disposition="rejected"):
                self._notify_input_settled(run_id)
            raise
        assert isinstance(resolved.receipt, RunMutationResult)
        return resolved.receipt

    def _prepare_sender(
        self,
        run_id: str,
        original: RunChanges,
        expected_revision: int | None,
        deadline: Deadline,
        seed_facts: RunFactSlice | None = None,
    ) -> tuple[RunChanges, tuple[storage.RunOutboxMessage, ...], int | None, RunFactSlice | None]:
        admitted = next(
            (
                change.record
                for change in original.changes
                if isinstance(change, PutProposal)
                and change.record.status in {"accepted", "waited"}
            ),
            None,
        )
        if not (
            admitted is not None
            and admitted.decisions
            and (
                admitted.decisions[0].kind == "signal"
                or (
                    admitted.decisions[0].kind == "wait"
                    and admitted.decisions[0].require_payload(WaitPayload).waiting_for
                )
            )
        ):
            return original, (), expected_revision, seed_facts
        sender_reads = RunReadSet(proposal_ids=(admitted.iteration_id,))
        source = self._load_seeded_facts(
            run_id,
            sender_reads,
            expected_revision=expected_revision,
            deadline=deadline,
            seed_facts=seed_facts,
            detached=False,
        )[0]
        original, outgoing = prepare_communication(self, source, original, admitted, deadline)
        return original, outgoing, source.revision, source

    def _build_storage_commit(
        self,
        facts: RunFactSlice,
        delta: RunFactChanges,
        mutation: RunMutationResult,
        *,
        occurred_at: str,
        outbox: tuple[storage.RunOutboxMessage, ...],
        inbox_update: storage.RunInboxUpdate | None,
        dispatch_originals: tuple[storage.OriginalRecord, ...],
        deadline: Deadline,
        outbox_updates: tuple[storage.RunOutboxUpdate, ...] = (),
    ) -> storage.StorageCommit:
        run_id = facts.header.run_id
        assert mutation.commit_id is not None
        registration, receivers = self._report_registration(run_id, facts, delta, deadline=deadline)
        originals = (
            mutation_originals(
                self._runtime_instance_id,
                facts,
                delta,
                mutation,
                occurred_at,
                receivers,
                registration=registration,
            )
            + dispatch_originals
        )
        return storage.StorageCommit(
            mutation.commit_id,
            self._scope(run_id),
            (storage.ExpectedRevision(run_id, facts.revision),),
            run_writes=(storage.RunWrite(run_id, delta),),
            outbox=outbox + child_terminal_message(self, facts, delta, mutation.after_revision),
            outbox_updates=outbox_updates,
            inbox_update=inbox_update,
            originals=originals,
        )

    def apply_detached(
        self,
        facts: RunFactSlice,
        changes: RunChanges,
        reads: RunReadSet,
        *,
        inbox_update: storage.RunInboxUpdate | None = None,
        outbox: tuple[storage.RunOutboxMessage, ...] = (),
        outbox_updates: tuple[storage.RunOutboxUpdate, ...] = (),
    ) -> RunMutationResult:
        """Settle stored messages without restoring a cold or retired Run's execution."""
        deadline = Deadline(self._call_timeout_s)
        before, delta, mutation = self._prepare(
            facts.header.run_id,
            changes,
            facts.revision,
            reads,
            deadline=deadline,
            detached=True,
            seed_facts=facts,
        )
        mutation = replace(mutation, commit_id=new_global_id("run_commit"))
        request = self._build_storage_commit(
            before,
            delta,
            mutation,
            occurred_at=changes.occurred_at,
            outbox=outbox,
            outbox_updates=outbox_updates,
            inbox_update=inbox_update,
            dispatch_originals=(),
            deadline=deadline,
        )
        self._commit_queue_write(
            self._budget_originals(request, changes.occurred_at, deadline), deadline
        )
        # Only the persisted work survives retirement. Never resume the Run to deliver it.
        if request.outbox:
            self._notify_outbox_ready(facts.header.run_id, commit_id=request.commit_id)
        if self._on_reports_ready is not None and any(item.receivers for item in request.originals):
            self._on_reports_ready(facts.header.run_id)
        return mutation

    def _apply(
        self,
        run_id: str,
        changes: RunChanges,
        *,
        expected_revision: int | None,
        capture: bool,
        recent_history_limit: int | None = None,
        additional_reads: RunReadSet | None = None,
        dispatch: tuple[storage.DispatchIntent, str] | None = None,
        handoff: tuple[AcceptanceTicket, bool] | None = None,
        skip_noop: bool = False,
        outbox: tuple[storage.RunOutboxMessage, ...] = (),
        inbox_update: storage.RunInboxUpdate | None = None,
        outbox_updates: tuple[storage.RunOutboxUpdate, ...] = (),
        loaded_facts: RunFactSlice | None = None,
    ) -> ResolvedRunCommit:
        prepared_dispatch = dispatch
        changes = _copy_input(changes)

        def prepare_and_submit(seed: RunFactSlice | None) -> ResolvedRunCommit:
            nonlocal prepared_dispatch
            try:
                return self._apply_once(
                    run_id,
                    changes,
                    expected_revision=expected_revision,
                    capture=capture,
                    recent_history_limit=recent_history_limit,
                    additional_reads=additional_reads,
                    dispatch=prepared_dispatch,
                    handoff=handoff,
                    skip_noop=skip_noop,
                    outbox=outbox,
                    inbox_update=inbox_update,
                    outbox_updates=outbox_updates,
                    seed_facts=seed,
                )
            except RetryRunWrite:
                if prepared_dispatch is not None:
                    prepared_dispatch = (prepared_dispatch[0], new_global_id("run_commit"))
                raise

        resolved = self._write_with_facts(run_id, prepare_and_submit, loaded_facts=loaded_facts)
        assert resolved is not None
        return resolved

    def _write_with_facts(
        self,
        run_id: str,
        submit: Callable[[RunFactSlice | None], ResolvedRunCommit | None],
        *,
        loaded_facts: RunFactSlice | None = None,
    ) -> ResolvedRunCommit | None:
        """Use a progression snapshot only for the first attempt on an unchanged lane."""
        seed, stamp = self._peek_progression_seed(run_id)
        owned = loaded_facts is not None and self._writer.owns(run_id)
        if owned:
            seed = loaded_facts

        def write(valid: bool) -> ResolvedRunCommit | None:
            nonlocal seed
            current, seed = seed, None
            return submit(current if valid or owned else None)

        try:
            resolved, finish = self._writer.call_with_stamp(run_id, write, seed_stamp=stamp)
        except BaseException:
            self._progression_cache.invalidate(run_id)
            raise
        self._store_post_commit_facts(run_id, resolved.after_facts if resolved else None, finish)
        return resolved

    def _store_post_commit_facts(
        self, run_id: str, after_facts: RunFactSlice | None, finish_stamp: int
    ) -> None:
        if not self._progression_cache.active_for(run_id):
            return
        if after_facts is not None and self._writer.lane_idle_stamp(run_id) == finish_stamp:
            self._progression_cache.put(
                run_id,
                after_facts,
                finish_stamp,
                self._control_cache_key(run_id),
            )
        else:
            self._progression_cache.invalidate(run_id)

    def _apply_once(
        self,
        run_id: str,
        changes: RunChanges,
        *,
        expected_revision: int | None,
        capture: bool,
        recent_history_limit: int | None = None,
        additional_reads: RunReadSet | None = None,
        dispatch: tuple[storage.DispatchIntent, str] | None = None,
        handoff: tuple[AcceptanceTicket, bool] | None = None,
        skip_noop: bool = False,
        outbox: tuple[storage.RunOutboxMessage, ...] = (),
        inbox_update: storage.RunInboxUpdate | None = None,
        outbox_updates: tuple[storage.RunOutboxUpdate, ...] = (),
        seed_facts: RunFactSlice | None = None,
    ) -> ResolvedRunCommit:
        deadline = Deadline(self._call_timeout_s)
        caller_pinned = expected_revision is not None
        retain_acceptance_on_conflict = handoff[1] if handoff is not None else False
        acceptance = handoff[0] if handoff is not None else None
        terminal = None
        try:
            original, outgoing, expected_revision, sender_facts = self._prepare_sender(
                run_id, changes, expected_revision, deadline, seed_facts=seed_facts
            )
            if any(
                isinstance(change, SetRunOutcome) and change.status in TERMINAL_RUN_STATUSES
                for change in original.changes
            ):
                original, cancelled = cancel_unclaimed_spawns(
                    self, run_id, original, deadline=deadline
                )
                outbox_updates += cancelled
            self._writer_seed.facts = sender_facts
            self._writer_seed.used = False
            try:
                facts, delta, mutation = self._prepare(
                    run_id,
                    original,
                    expected_revision,
                    dispatch_reads(dispatch[0], sender_facts)
                    if dispatch
                    else (additional_reads or RunReadSet()),
                    deadline=deadline,
                )
                used_seed = bool(getattr(self._writer_seed, "used", False))
            finally:
                self._writer_seed.facts = None
                self._writer_seed.used = False
            if (
                skip_noop
                and not mutation.changed
                and dispatch is None
                and not outgoing
                and not outbox
                and not outbox_updates
                and inbox_update is None
            ):
                return self._skip_noop_commit(
                    run_id,
                    facts,
                    delta,
                    mutation,
                    acceptance,
                    capture=capture,
                    recent_history_limit=recent_history_limit,
                    deadline=deadline,
                )
            dispatch_originals: tuple[storage.OriginalRecord, ...] = ()
            if dispatch is not None:
                intent = dispatch[0]
                validate_dispatch(facts, delta, intent)
                reference = storage.OriginalRef(f"dispatch:{intent.call_id}", 1, run_id)
                dispatch_originals = (storage.OriginalRecord(reference, intent),)
                outgoing += spawn_message(intent, mutation)
                if not mutation.changed:
                    mutation = replace(
                        mutation,
                        changed=True,
                        after_revision=facts.revision + 1,
                        after=replace(mutation.after, state_revision=facts.revision + 1),
                    )
            frame = (
                StateCapture.after_changes(
                    self._export(
                        run_id,
                        facts.revision,
                        recent_history_limit=recent_history_limit,
                        deadline=deadline,
                    ),
                    delta,
                    mutation.after_revision,
                    control=self._control.snapshot(run_id),
                )
                if capture
                else None
            )
            commit_id = dispatch[1] if dispatch else new_global_id("run_commit")
            mutation = replace(mutation, commit_id=commit_id)
            request = self._build_storage_commit(
                facts,
                delta,
                mutation,
                occurred_at=original.occurred_at,
                outbox=outbox + outgoing,
                inbox_update=inbox_update,
                dispatch_originals=dispatch_originals,
                deadline=deadline,
                outbox_updates=outbox_updates,
            )
            request = self._budget_originals(request, original.occurred_at, deadline)
            terminal = self._reserve_terminal(request, mutation, acceptance)
            effect_changes = tuple(
                change
                for change in original.changes
                if isinstance(
                    change, (ApplyDeviceEffectVerification, ApplyAppDeviceEffectInference)
                )
            )
            if effect_changes:
                if len(original.changes) != 1 or acceptance is not None:
                    raise ValueError("Effect verification requires its own original acceptance.")
                effect = effect_changes[0]
                if effect.operation.device_id is None or effect.operation.dispatch_epoch is None:
                    raise ValueError("Effect verification requires its original device binding.")
                acceptance = self._control.devices.begin_effect_acceptance(
                    effect.proof.root_run_id, generation=effect.proof.generation
                )
                if acceptance is None:
                    raise ControlDecisionUnavailable("Original effect verification was superseded.")
            candidate = PreparedCommit(
                request,
                acceptance,
                mutation=mutation,
                capture=frame,
                terminal=terminal,
                retain_handoff=retain_acceptance_on_conflict,
                io_deadline=deadline,
                before_facts=facts,
                delta=delta,
                retry_on_conflict=used_seed and not caller_pinned,
                release_handoff_on_retry=bool(effect_changes),
            )
        except Exception as error:
            if terminal is not None:
                self._control.resolve_terminal(terminal, outcome="not_committed")
            if retain_acceptance_on_conflict and isinstance(error, TimeoutError):
                # An actual return cannot be recreated. No transaction was submitted
                # in this attempt, so retry its same payload on the writer.
                sleep(0.01)
                raise RetryRunWrite from error
            keep_conflict_acceptance = retain_acceptance_on_conflict and isinstance(
                error, (RunRevisionConflict, RunEvidencePending)
            )
            if acceptance is not None and not keep_conflict_acceptance:
                if self._control.calls.finish_acceptance(acceptance, disposition="rejected"):
                    self._notify_input_settled(acceptance.run_id)
            raise
        return self._submit(candidate)

    def _skip_noop_commit(
        self,
        run_id: str,
        facts: RunFactSlice,
        delta: RunFactChanges,
        mutation: RunMutationResult,
        acceptance: AcceptanceTicket | None,
        *,
        capture: bool,
        recent_history_limit: int | None,
        deadline: Deadline,
    ) -> ResolvedRunCommit:
        frame = (
            StateCapture.after_changes(
                self._export(
                    run_id,
                    facts.revision,
                    recent_history_limit=recent_history_limit,
                    deadline=deadline,
                ),
                delta,
                mutation.after_revision,
                control=self._control.snapshot(run_id),
            )
            if capture
            else None
        )
        if acceptance is not None:
            self._mark_return_recorded(acceptance)
            if self._control.calls.finish_acceptance(
                acceptance, disposition="committed", committed_revision=facts.revision
            ):
                self._notify_input_settled(acceptance.run_id)
        return ResolvedRunCommit(mutation, frame, project_fact_slice(facts, delta, mutation))

    def _mark_return_recorded(self, handoff: AcceptanceTicket) -> None:
        if handoff.call_id is not None and handoff.run_id is not None:
            self._control.calls.mark_return_recorded(handoff.run_id, handoff.call_id)

    def _notify_cleanup_ready(self, run_id: str) -> None:
        if self._on_cleanup_ready is None:
            return
        try:
            self._on_cleanup_ready(run_id)
        except Exception as error:
            _log_notification_failure(
                "Original cleanup dependency notification remains pending.",
                run_id,
                error,
            )

    def _notify_input_settled(self, run_id: str | None) -> None:
        if self._on_input_settled is None:
            return
        try:
            self._on_input_settled(run_id)
        except Exception as error:
            # A settled input stays settled even if both notification and
            # diagnostics fail. Control retains the original dirty input.
            _log_notification_failure(
                "Original progression dependency notification remains pending.",
                run_id,
                error,
            )

    def _notify_inbox_commit(self, mutation: RunMutationResult) -> None:
        if self._on_inbox_commit is None:
            return
        try:
            self._on_inbox_commit(mutation)
        except Exception as error:
            _log_notification_failure(
                "Committed Run inbox notification failed.",
                mutation.run_id,
                error,
                commit_id=mutation.commit_id,
            )

    def _notify_outbox_ready(self, run_id: str | None, *, commit_id: str | None = None) -> None:
        if self._on_outbox_ready is None:
            return
        try:
            self._on_outbox_ready()
        except Exception as error:
            _log_notification_failure(
                "Persisted Run messages await delivery.", run_id, error, commit_id=commit_id
            )

    def _report_registration(
        self,
        run_id: str,
        facts: RunFactSlice,
        delta: RunFactChanges,
        *,
        deadline: Deadline,
    ) -> tuple[storage.RunRegistration | None, tuple[str, ...]]:
        """Use the original local lineage even while external identity is pending."""
        header = delta.header or facts.header
        if header.extension_snapshot_id is not None or not (
            delta.result_changed
            or header.metadata.get("cleanup") != facts.header.metadata.get("cleanup")
        ):
            return None, self._record_receivers
        registration = self.read_registration(run_id, deadline=deadline)
        if registration.header.parent_run_id is not None:
            reply = self._read(
                run_id,
                storage.ReadOriginal(storage.OriginalRef("registration-reply", 1, run_id)),
                deadline=deadline,
            ).value
            if (
                isinstance(reply, storage.OriginalRecord)
                and isinstance(reply.payload, ChildRunRegistrationResult)
                and reply.payload.status == "rejected"
                and reply.payload.external_run_id is None
                and self.read_binding(run_id, deadline=deadline) is None
            ):
                return registration, ()
        return registration, self._record_receivers

    def read_inbox_facts(
        self,
        run_id: str,
        reads: RunReadSet,
        *,
        expected_revision: int | None = None,
        deadline: Deadline | None = None,
    ) -> RunFactSlice:
        """Read canonical facts for passive Inbox delivery without granting live Run authority."""
        facts = self._read(
            run_id, storage.ReadRunFacts(reads, expected_revision), deadline=deadline
        ).value
        if not isinstance(facts, RunFactSlice):
            raise KeyError(run_id)
        return facts

    def _load_seeded_facts(
        self,
        run_id: str,
        reads: RunReadSet,
        *,
        expected_revision: int | None,
        deadline: Deadline,
        seed_facts: RunFactSlice | None,
        detached: bool,
    ) -> tuple[RunFactSlice, bool]:
        read = self.read_inbox_facts if detached else self.read_facts
        if seed_facts is not None and (
            expected_revision is None or seed_facts.revision == expected_revision
        ):
            if facts_cover_reads(seed_facts, reads):
                return seed_facts, True
            try:
                extra = read(
                    run_id,
                    missing_reads(seed_facts, reads),
                    expected_revision=seed_facts.revision,
                    deadline=deadline,
                )
            except RunRevisionConflict:
                if expected_revision is not None:
                    raise
            else:
                return merge_fact_slices(seed_facts, extra), True
        return read(run_id, reads, expected_revision=expected_revision, deadline=deadline), False

    def _prepare(
        self,
        run_id: str,
        changes: RunChanges,
        expected_revision: int | None,
        additional: RunReadSet,
        *,
        deadline: Deadline,
        detached: bool = False,
        seed_facts: RunFactSlice | None = None,
    ) -> tuple[RunFactSlice, RunFactChanges, RunMutationResult]:
        if seed_facts is None and not detached:
            seed_facts = getattr(self._writer_seed, "facts", None)
            self._writer_seed.facts = None
        facts, delta, mutation, used_seed = self._prepare_seeded(
            run_id,
            changes,
            expected_revision,
            additional,
            deadline=deadline,
            detached=detached,
            seed_facts=seed_facts,
        )
        self._writer_seed.used = used_seed
        return facts, delta, mutation

    def _prepare_seeded(
        self,
        run_id: str,
        changes: RunChanges,
        expected_revision: int | None,
        additional: RunReadSet,
        *,
        deadline: Deadline,
        detached: bool = False,
        seed_facts: RunFactSlice | None = None,
    ) -> tuple[RunFactSlice, RunFactChanges, RunMutationResult, bool]:
        reads = merge_reads(required_run_reads(changes), additional)
        facts, used_seed = self._load_seeded_facts(
            run_id,
            reads,
            expected_revision=expected_revision,
            deadline=deadline,
            seed_facts=seed_facts,
            detached=detached,
        )
        while True:
            expanded = expand_run_reads(facts, changes, requested=reads)
            if not facts_cover_reads(facts, expanded):
                facts, used_seed = self._expand_facts(
                    run_id,
                    facts,
                    expanded,
                    expected_revision=expected_revision,
                    deadline=deadline,
                    detached=detached,
                    used_seed=used_seed,
                )
                reads = expanded
                continue
            delta, mutation = apply_run_changes(facts, changes)
            expanded = report_reads(facts, delta, expanded)
            expanded = self._report_proposal_reads(
                run_id, facts, delta, expanded, deadline=deadline
            )
            if facts_cover_reads(facts, expanded):
                return facts, delta, mutation, used_seed
            facts, used_seed = self._expand_facts(
                run_id,
                facts,
                expanded,
                expected_revision=expected_revision,
                deadline=deadline,
                detached=detached,
                used_seed=used_seed,
            )
            reads = expanded

    def _expand_facts(
        self,
        run_id: str,
        facts: RunFactSlice,
        expanded: RunReadSet,
        *,
        expected_revision: int | None,
        deadline: Deadline,
        detached: bool,
        used_seed: bool,
    ) -> tuple[RunFactSlice, bool]:
        read = self.read_inbox_facts if detached else self.read_facts
        try:
            extra = read(
                run_id,
                missing_reads(facts, expanded),
                expected_revision=facts.revision,
                deadline=deadline,
            )
        except RunRevisionConflict:
            if used_seed and expected_revision is None:
                return read(run_id, expanded, expected_revision=None, deadline=deadline), False
            raise
        return merge_fact_slices(facts, extra), used_seed

    @staticmethod
    def _check_dispatch_original(
        run_id: str, revision: int, existing: storage.StorageReadResult
    ) -> None:
        if existing.revision != revision:
            if existing.revision is None:
                raise KeyError(run_id)
            raise RunRevisionConflict(run_id, revision, existing.revision)
        if existing.value is not None:
            raise storage.StorageError(
                "dispatch_already_recorded",
                "Use the original confirmed dispatch receipt; an invocation cannot be restaged.",
            )

    def _report_proposal_reads(
        self,
        run_id: str,
        facts: RunFactSlice,
        delta: RunFactChanges,
        reads: RunReadSet,
        *,
        deadline: Deadline,
    ) -> RunReadSet:
        proposal_ids = dict.fromkeys(reads.proposal_ids)
        for group in delta.groups:
            if group.iteration_id is None:
                result = self._read(
                    run_id,
                    storage.ReadGroupProposal(group.group_id, facts.revision),
                    deadline=deadline,
                )
                if result.value is not None:
                    from lagrange_os.harness.loop.proposal import ProposalRecord

                    if not isinstance(result.value, ProposalRecord):
                        raise TypeError("Storage returned an invalid group proposal association.")
                    proposal_ids[result.value.iteration_id] = None
        return replace(reads, proposal_ids=tuple(proposal_ids))

    def _reserve_terminal(
        self,
        request: storage.StorageCommit,
        mutation: RunMutationResult,
        acceptance: AcceptanceTicket | None,
    ) -> TerminalTicket | None:
        if (
            mutation.after.status not in TERMINAL_RUN_STATUSES
            or mutation.before.status == mutation.after.status
        ):
            return None
        snapshot = self._control.snapshot(mutation.run_id)
        status = mutation.after.status
        assert status == "succeeded" or status == "failed" or status == "cancelled"
        generation = snapshot.generation
        expires_at = None
        if status == "succeeded":
            header = next(
                (
                    write.changes.header
                    for write in request.run_writes
                    if write.run_id == mutation.run_id
                ),
                None,
            )
            assessment = header.latest_assessment if header is not None else None
            if assessment is None:
                raise ControlDecisionUnavailable(
                    "Successful terminal candidate has no original assessment."
                )
            generation = assessment.context.control_generation
            required = {item.criterion_id for item in assessment.criteria if item.required}
            deadlines = [
                item.valid_until
                for item in assessment.results
                if item.criterion_id in required
                and item.status == "passed"
                and item.valid_until is not None
            ]
            expires_at = (
                min(deadlines, key=lambda value: parse_iso(value, "valid_until"))
                if deadlines
                else None
            )
        ticket = self._control.reserve_terminal(
            mutation.run_id,
            request.commit_id,
            source_revision=mutation.before_revision,
            generation=generation,
            status=status,
            acceptance=acceptance,
            expires_at=expires_at,
            on_input_settled=self._on_input_settled,
        )
        if ticket is None:
            raise ControlDecisionUnavailable(
                "Original terminal decision is not admissible at this control revision."
            )
        return ticket

    def _budget_originals(
        self, request: storage.StorageCommit, started_at: str, deadline: Deadline
    ) -> storage.StorageCommit:
        """Check dispatch uniqueness and reuse durable report budgets in one read pass."""
        pending = [
            (index, original)
            for index, original in enumerate(request.originals)
            if original.receivers or isinstance(original.payload, storage.DispatchIntent)
        ]
        stored = self._read_stored_originals(pending, request.scope.run_id, deadline)
        originals = []
        for index, original in enumerate(request.originals):
            existing = stored.get(index)
            if isinstance(original.payload, storage.DispatchIntent):
                assert original.reference.run_id is not None and existing is not None
                self._check_dispatch_original(
                    original.reference.run_id, original.payload.source_revision, existing
                )
            found = existing.value if existing is not None else None
            if isinstance(found, storage.OriginalRecord):
                originals.append(
                    replace(
                        original,
                        started_at=found.started_at,
                        deadline_at=found.deadline_at,
                        attempt_limit=found.attempt_limit,
                    )
                )
                continue
            originals.append(
                original_with_budget(
                    original,
                    started_at=started_at,
                    timeout_s=self._report_timeout_s,
                    attempt_limit=self._report_attempt_limit,
                )
                if original.receivers
                else original
            )
        return replace(
            request,
            originals=tuple(originals),
        )

    def _read_stored_originals(
        self,
        pending: list[tuple[int, storage.OriginalRecord]],
        run_id: str | None,
        deadline: Deadline,
    ) -> dict[int, storage.StorageReadResult]:
        """Keep the revision and payload paired for both batched and individual reads."""
        if not pending:
            return {}
        read_many = getattr(self._storage, "read_many", None)
        if callable(read_many) and len(pending) > 1:
            calls = [
                (self._scope(original.reference.run_id), storage.ReadOriginal(original.reference))
                for _, original in pending
            ]
            with self._query_use(run_id):
                results = read_many(calls, timeout_s=deadline.remaining())
        else:
            results = (
                self._read(
                    original.reference.run_id,
                    storage.ReadOriginal(original.reference),
                    deadline=deadline,
                )
                for _, original in pending
            )
        return {index: result for (index, _), result in zip(pending, results, strict=True)}

    def _submit(self, candidate: PreparedCommit) -> ResolvedRunCommit:
        """Resolve the original receipt within this writer before preparing a successor."""
        request = candidate.request
        deadline = candidate.io_deadline
        known = partial(self._known_run_outcome, candidate)
        with self._query_use(request.scope.run_id):
            try:
                outgoing = deep_copy_contract_value(request)
                timeout_s = deadline.remaining()
                for message in outgoing.outbox:
                    if message.kind == "spawn_child":
                        self._control.spawns.begin(message.source_run_id, message.target_run_id)
            except Exception:
                self._discard(candidate, "not_committed")
                raise
            unknown = False
            try:
                result = self._write_outcome(
                    partial(self._storage.commit, outgoing, timeout_s=timeout_s), known
                )
                unknown = result.status == "unknown"
                if unknown:
                    result = self._resolve_write(request, known)
            except (storage.StorageError, TimeoutError) as error:
                if candidate.terminal is not None and (
                    isinstance(error, TimeoutError) or error.code == "resolve_commit_timeout"
                ):
                    self._control.abandoned.retain_terminal_write(candidate.terminal, candidate)
                # A failed lookup cannot turn an unknown submission into a definitive rejection.
                if candidate.approval_write is not None and (
                    unknown or isinstance(error, TimeoutError) or error.code == "invalid_receipt"
                ):
                    raise PendingApprovalCommit(candidate) from error
                # A malformed first receipt is as inconclusive as a timed-out lookup.
                if request.scope.run_id is not None and (
                    request.outbox_updates
                    or any(item.kind == "spawn_child" for item in request.outbox)
                ):
                    self._control.spawns.retain_write(
                        request.scope.run_id, request.commit_id, request
                    )
                raise
            if request.outbox or request.outbox_updates:
                settle_spawn_writes(self, request, candidate.mutation, result)
            if result.status == "not_committed" and (
                unknown or candidate.approval_write == "retire"
            ):
                self._discard(candidate, "not_committed", retry=True)
                raise RetryRunWrite
            if unknown:
                deadline = Deadline(self._call_timeout_s)
            if result.status != "committed":
                if (
                    result.status == "conflict"
                    and result.reason == "revision_conflict"
                    and candidate.retry_on_conflict
                ):
                    self._discard(candidate, "conflict", retry=True)
                    raise RetryRunWrite
                self._reject(candidate, result, deadline=deadline)
            assert result.receipt is not None
        return self._publish(candidate, result.receipt)

    def wake_pending_writes(self) -> bool:
        """Route due receipt checks to their existing Run workers after storage returns."""
        sampled = monotonic()
        pending = self._control.abandoned
        waiting, terminals = pending.terminal_rechecks(sampled)
        dispatch_waiting, dispatches = pending.dispatch_rechecks(sampled)
        for run_id in terminals:
            self._notify_cleanup_ready(run_id)
        for submit in dispatches:
            submit()
        return waiting or dispatch_waiting

    def _check_receipt(self, candidate: PreparedCommit) -> storage.StorageCommitResult:
        request = candidate.request
        return self._write_outcome(
            partial(
                self._storage.resolve_commit,
                request.scope,
                request.commit_id,
                timeout_s=min(1.0, self._call_timeout_s),
            ),
            partial(self._known_run_outcome, candidate),
        )

    def resolve_pending_approval(
        self, candidate: PreparedCommit, guard: AcceptanceTicket
    ) -> RunMutationResult | Literal["unknown", "not_committed"]:
        """Publish the original while its sealed invocation still holds the input guard."""
        with self._query_use(candidate.request.scope.run_id):
            result = self._check_receipt(candidate)
        if not guard.active or result.status == "unknown":
            return "unknown"
        if result.status != "committed":
            return "not_committed"
        assert result.receipt is not None
        resolved = self._publish(candidate, result.receipt)
        assert isinstance(resolved.receipt, RunMutationResult)
        return resolved.receipt

    def resolve_pending_terminal(self, ticket: TerminalTicket) -> bool:
        """Check one receipt on its own Run writer. Unknown never authorizes resubmission."""
        if not self._writer.owns(ticket.run_id):
            return self._writer.call(ticket.run_id, partial(self.resolve_pending_terminal, ticket))
        candidate = self._control.abandoned.pending_terminal_write(ticket)
        if candidate is None:
            return False
        assert isinstance(candidate, PreparedCommit) and candidate.terminal == ticket
        request = candidate.request
        with self._query_use(ticket.run_id):
            result = self._check_receipt(candidate)
            if (
                result.status == "unknown"
                or self._control.abandoned.pending_terminal_write(ticket) is not candidate
            ):
                return False
            if request.outbox or request.outbox_updates:
                settle_spawn_writes(self, request, candidate.mutation, result)
            if result.status == "not_committed":
                self._discard(candidate, "not_committed", retry=True)
                return True
            if result.status == "conflict":
                self._reject(candidate, result)
            assert result.receipt is not None
        self._publish(candidate, result.receipt)
        return True

    def _known_run_outcome(
        self, candidate: PreparedCommit, result: storage.StorageCommitResult
    ) -> bool:
        if not self._known_outcome(candidate.request, result):
            return False
        if candidate.mutation is None or result.status != "committed":
            return True
        assert result.receipt is not None
        mutation = candidate.mutation
        return any(
            item.run_id == mutation.run_id and item.revision == mutation.after_revision
            for item in result.receipt.revisions
        )

    @staticmethod
    def _known_outcome(request: storage.StorageCommit, result: storage.StorageCommitResult) -> bool:
        if result.status != "committed":
            return result.status != "unknown"
        receipt = result.receipt
        return (
            receipt is not None
            and receipt.commit_id == request.commit_id
            and receipt.content_digest == storage.storage_commit_digest(request)
            and _receipt_matches_revisions(request, receipt)
        )

    def _raise_resolve_timeout(
        self, commit_id: str, *, attempts: int, delay: float, started_at: float
    ) -> NoReturn:
        self._writer.retry_timeout(delay, started_at=started_at)
        raise storage.StorageError(
            "resolve_commit_timeout",
            f"Original storage commit {commit_id} remained unknown after "
            f"{attempts} resolution attempts.",
        )

    def _resolve_write(
        self,
        request: storage.StorageCommit,
        known: Callable[[storage.StorageCommitResult], bool],
    ) -> storage.StorageCommitResult:
        delay = 0.05
        started_at = monotonic()
        deadline_at = started_at + self._call_timeout_s
        attempts = 0
        while True:
            remaining = deadline_at - monotonic()
            if attempts > 0 and (remaining <= 0 or attempts >= _MAX_RESOLVE_WRITE_ATTEMPTS):
                self._raise_resolve_timeout(
                    request.commit_id, attempts=attempts, delay=delay, started_at=started_at
                )
            cap = self._call_timeout_s if attempts == 0 else min(self._call_timeout_s, remaining)
            timeout_s = self._writer.retry_timeout(cap, started_at=started_at)
            attempts += 1
            result = self._write_outcome(
                partial(
                    self._storage.resolve_commit,
                    request.scope,
                    request.commit_id,
                    timeout_s=timeout_s,
                ),
                known,
            )
            if result.status != "unknown":
                return result
            remaining = deadline_at - monotonic()
            if remaining <= 0 or attempts >= _MAX_RESOLVE_WRITE_ATTEMPTS:
                self._raise_resolve_timeout(
                    request.commit_id, attempts=attempts, delay=delay, started_at=started_at
                )
            sleep(self._writer.retry_timeout(min(delay, remaining), started_at=started_at))
            delay = min(delay * 2, 2.0)

    @staticmethod
    def _write_outcome(
        attempt: Callable[[], storage.StorageCommitResult],
        known: Callable[[storage.StorageCommitResult], bool],
    ) -> storage.StorageCommitResult:
        """Only transient I/O or an explicit unknown can leave an ambiguous commit."""
        try:
            result = attempt()
        except (TimeoutError, OSError):
            return storage.StorageCommitResult("unknown")
        except storage.StorageError as error:
            if error.code not in {"storage_timeout", "backend_unavailable"}:
                raise
            return storage.StorageCommitResult("unknown", reason=error.code)
        if not isinstance(result, storage.StorageCommitResult) or (
            result.status not in {"committed", "conflict", "unknown", "not_committed"}
            or (result.status != "unknown" and not known(result))
            or (result.status != "committed" and result.receipt is not None)
        ):
            raise storage.StorageError(
                "invalid_receipt", "Invalid receipt for the original storage write."
            )
        return result

    def _publish(
        self, candidate: PreparedCommit, receipt: storage.StorageReceipt
    ) -> ResolvedRunCommit:
        run_id = candidate.request.scope.run_id
        revision = next(item.revision for item in receipt.revisions if item.run_id == run_id)
        mutation = candidate.mutation
        input_revision = None
        local = self._control.find_snapshot(run_id) if run_id is not None else None
        if mutation is not None:
            from lagrange_os.runtime.recovery.execution import publish_execution_controls

            assert run_id is not None and revision is not None
            publish_execution_controls(
                self._control, tuple(record for _, record in mutation.operation_changes)
            )
            mutation = replace(
                mutation,
                commit_id=receipt.commit_id,
                computation_input_ids=tuple(
                    (original.payload.kind, original.payload.call_id)
                    for original in candidate.request.originals
                    if isinstance(original.payload, storage.ComputationInput)
                ),
                after=replace(
                    mutation.after,
                    has_recovery=local is not None and local.recovery_blocked,
                    diagnostic_execution=local is not None
                    and self._control.is_diagnostic_run(run_id)
                    and self._control.execution_permitted(run_id),
                ),
            )
            publish_wake_consumption(self._diagnostics, mutation)
            # An approved group can resume at the same planning revision. The
            # Inbox receipt supplies that wake even after the call was retired.
            approval_ready = (
                candidate.request.inbox_update is not None
                and mutation.before.planning_eligibility != "resume_approval"
                and mutation.after.planning_eligibility == "resume_approval"
            )
            if approval_ready or (
                mutation.after.planning_input_revision != mutation.before.planning_input_revision
            ):
                input_revision = mutation.after.planning_input_revision
        if candidate.terminal is not None:
            assert revision is not None
            self._control.resolve_terminal(
                candidate.terminal, outcome="committed", committed_revision=revision
            )
        handoff = candidate.handoff
        if handoff is not None:
            assert revision is not None
            self._mark_return_recorded(handoff)
            self._control.calls.finish_acceptance(
                handoff, disposition="committed", committed_revision=revision
            )
        if (
            run_id is not None
            and input_revision is not None
            and local is not None
            and not local.terminal_committed
        ):
            self._control.notify(run_id, input_revision)
        if candidate.request.originals and self._on_originals_committed is not None:
            self._on_originals_committed(candidate.request.originals)
        if candidate.request.outbox:
            self._notify_outbox_ready(run_id, commit_id=receipt.commit_id)
        if candidate.request.inbox_update is not None and mutation is not None:
            if (
                self._on_peer_input is not None
                and input_revision is not None
                and local is not None
                and not local.closing
                and self._control.execution_permitted(mutation.run_id)
            ):
                try:
                    self._on_peer_input(mutation.run_id)
                except Exception as error:
                    _log_notification_failure(
                        "Committed Run input awaits planning.",
                        mutation.run_id,
                        error,
                        commit_id=receipt.commit_id,
                        input_revision=input_revision,
                    )
        after_facts = (
            project_fact_slice(candidate.before_facts, candidate.delta, mutation)
            if mutation is not None
            and candidate.before_facts is not None
            and candidate.delta is not None
            else None
        )
        return ResolvedRunCommit(mutation or receipt, candidate.capture, after_facts)

    def _reject(
        self,
        candidate: PreparedCommit,
        result: storage.StorageCommitResult,
        *,
        deadline: Deadline | None = None,
    ) -> NoReturn:
        deadline = deadline or Deadline(self._call_timeout_s)
        outcome = result.status
        assert outcome == "conflict" or outcome == "not_committed"
        changed_scope: storage.ExpectedRevision | None = None
        actual: int | None = None
        try:
            if result.status == "conflict" and result.reason == "revision_conflict":
                for expected in candidate.request.expected_revisions:
                    scope = self._scope(expected.run_id)
                    query = (
                        storage.ReadRuntime() if expected.run_id is None else storage.ReadRunFacts()
                    )
                    observed = self._storage.read(scope, query, timeout_s=deadline.remaining())
                    if observed.revision != expected.revision:
                        changed_scope, actual = expected, observed.revision
                        break
        finally:
            self._discard(candidate, outcome)
        if result.status == "conflict" and result.reason == "revision_conflict":
            if changed_scope is None or changed_scope.run_id is None:
                raise storage.StorageError(
                    "revision_conflict",
                    "Atomic scope facts changed before this original candidate committed.",
                )
            if changed_scope.revision is None or actual is None:
                raise storage.StorageError(
                    "missing_run", "Run facts disappeared while resolving a known conflict."
                )
            raise RunRevisionConflict(changed_scope.run_id, changed_scope.revision, actual)
        raise storage.StorageError(
            result.reason or "commit_not_applied",
            "The original storage submission definitively did not apply.",
        )

    def _discard(
        self,
        candidate: PreparedCommit,
        outcome: Literal["conflict", "not_committed"],
        *,
        retry: bool = False,
    ) -> None:
        if candidate.terminal is not None:
            self._control.resolve_terminal(candidate.terminal, outcome=outcome)
        release_handoff = (
            candidate.release_handoff_on_retry if retry else not candidate.retain_handoff
        )
        if candidate.handoff is not None and release_handoff:
            self._control.calls.finish_acceptance(candidate.handoff, disposition="rejected")
            if candidate.handoff.run_id != candidate.request.scope.run_id:
                self._notify_input_settled(candidate.handoff.run_id)
        self._notify_input_settled(candidate.request.scope.run_id)
