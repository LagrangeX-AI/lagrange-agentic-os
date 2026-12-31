"""Actual storage I/O and original unknown submissions for report delivery."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock
from typing import TYPE_CHECKING, Iterator, Literal
from uuid import uuid4

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime

Phase = Literal["handoff", "runtime"]
_LOGGER = get_structured_logger(__name__)
_EXPIRED_HANDOFF_RESOLVE_TIMEOUT_S = 1.0
_MAX_RETIRED_UNRESOLVED = 256


@dataclass(frozen=True)
class RetiredHandoff:
    """Audit record for a handoff commit retired after its ACK save deadline expired."""

    commit_id: str
    scope: storage.StorageScope
    references: tuple[storage.OriginalRef, ...]
    reason: str
    sealed: bool


def _ack_expired(deadline: Deadline | None) -> bool:
    if deadline is None:
        return False
    try:
        deadline.remaining()
    except TimeoutError:
        return True
    return False


@dataclass(frozen=True)
class Submission:
    """One unconfirmed original I/O candidate, never a report queue or receipt cache."""

    request: storage.StorageCommit
    phase: Phase
    ack_deadline: Deadline | None = None
    sealed: bool = False
    references: tuple[storage.OriginalRef, ...] = ()


class DeliveryCommits:
    """Retain exact unconfirmed writes until their storage outcome resolves.

    Each entry is installed before I/O and resolved only by its actual writer.
    A real handoff watermark advance or terminal marker remains owned after its
    physical submission is proven absent, including admission failure and expiry
    of its original save budget.
    """

    def __init__(self, runtime: AgentRuntime, *, original_limit: int = 128) -> None:
        self._runtime = runtime
        self._pending: dict[str, Submission] = {}
        self._original_limit = original_limit
        self._original_lock = Lock()
        self._active: set[str] = set()
        self._runtime_originals: dict[storage.OriginalRef, storage.OriginalRecord] = {}
        self._retired_unresolved: deque[RetiredHandoff] = deque(maxlen=_MAX_RETIRED_UNRESOLVED)

    def retain_runtime_original(self, original: storage.OriginalRecord) -> storage.OriginalRecord:
        """Fix the first locally accepted report before I/O; CAS only rebuilds its envelope."""
        with self._original_lock:
            previous = self._runtime_originals.get(original.reference)
            if previous is not None:
                return previous
            if len(self._runtime_originals) >= self._original_limit:
                raise BufferError("Original Runtime report capacity is exhausted.")
            self._runtime_originals[original.reference] = original
            return original

    def runtime_originals(self) -> tuple[storage.OriginalRecord, ...]:
        """Return only unpersisted immutable candidates, never a copy of canonical history."""
        with self._original_lock:
            return tuple(self._runtime_originals.values())

    def discard_runtime_original(self, reference: storage.OriginalRef) -> None:
        with self._original_lock:
            self._runtime_originals.pop(reference, None)

    @contextmanager
    def use_storage(self) -> Iterator[None]:
        """Track the real Runtime-owned storage user until its actual return."""
        control = self._runtime._control
        use = control.resources.acquire_resources((self._runtime._storage_resource_id,))
        try:
            yield
        finally:
            control.resources.release_resources(use)

    def submit(
        self,
        request: storage.StorageCommit,
        phase: Phase,
        *,
        deadline: Deadline | None = None,
        previous: Submission | None = None,
        references: tuple[storage.OriginalRef, ...] = (),
    ) -> storage.StorageCommitResult:
        """Submit once; an ambiguous result retains exactly this identity and payload."""
        deadline = deadline or Deadline(self._runtime._scene_profile.call_timeout_s)
        candidate = Submission(
            request,
            phase,
            ack_deadline=(previous.ack_deadline if previous is not None else deadline)
            if phase == "handoff"
            else None,
            references=references or (previous.references if previous is not None else ()),
        )
        with self._original_lock:
            if any(
                original.request.scope == request.scope
                and (original.phase == "runtime") == (phase == "runtime")
                and original != previous
                for original in self._pending.values()
            ):
                return storage.StorageCommitResult("unknown", reason="original_commit_busy")
            if previous is not None:
                if self._pending.get(previous.request.commit_id) != previous:
                    return storage.StorageCommitResult("unknown", reason="original_commit_busy")
                self._pending.pop(previous.request.commit_id, None)
            self._pending[request.commit_id] = candidate
            self._active.add(request.commit_id)
        try:
            result = self._submit_once(candidate, deadline)
            return self._finish(candidate, result)
        finally:
            with self._original_lock:
                self._active.discard(request.commit_id)

    def _submit_once(
        self, candidate: Submission, deadline: Deadline
    ) -> storage.StorageCommitResult:
        request = candidate.request
        submitted = False
        try:
            with self.use_storage():
                timeout_s = deadline.remaining()
                if candidate.ack_deadline is not None:
                    timeout_s = min(timeout_s, candidate.ack_deadline.remaining())
                submitted = True
                return self._runtime._storage.commit(request, timeout_s=timeout_s)
        except Exception:
            return storage.StorageCommitResult(
                "unknown" if submitted else "not_committed", reason="storage_io_unconfirmed"
            )

    def resolve(
        self,
        run_id: str | None,
        *,
        facts: bool = False,
        deadline: Deadline | None = None,
        retire_expired: bool = False,
    ) -> tuple[tuple[Submission, storage.StorageCommitResult], ...]:
        """Resolve pending writes within each original handoff save deadline."""
        deadline = deadline or Deadline(self._runtime._scene_profile.call_timeout_s)
        resolved: list[tuple[Submission, storage.StorageCommitResult]] = []
        should_retire = retire_expired or self._runtime._control.is_closing
        for candidate in self.unconfirmed():
            if candidate.request.scope.run_id != run_id or (candidate.phase == "runtime") != facts:
                continue
            result = self._resolve_candidate(candidate, deadline, should_retire=should_retire)
            if result is not None:
                resolved.append((candidate, result))
        return tuple(resolved)

    def _resolve_candidate(
        self, candidate: Submission, deadline: Deadline, *, should_retire: bool
    ) -> storage.StorageCommitResult | None:
        if _ack_expired(candidate.ack_deadline):
            return self._settle_expired_handoff(candidate) if should_retire else None
        try:
            attempt = Deadline(deadline.remaining())
            if candidate.ack_deadline is not None:
                attempt.tighten(candidate.ack_deadline.remaining())
        except TimeoutError:
            return None
        commit_id = candidate.request.commit_id
        with self._original_lock:
            if commit_id in self._active or self._pending.get(commit_id) != candidate:
                return None
            self._active.add(commit_id)
        try:
            if candidate.sealed:
                return self._retry_handoff(candidate, attempt)
            return self._resolve_unsealed(candidate, attempt)
        finally:
            with self._original_lock:
                self._active.discard(commit_id)

    def _resolve_unsealed(
        self, candidate: Submission, attempt: Deadline
    ) -> storage.StorageCommitResult:
        try:
            with self.use_storage():
                result = self._runtime._storage.resolve_commit(
                    candidate.request.scope,
                    candidate.request.commit_id,
                    timeout_s=attempt.remaining(),
                )
        except Exception:
            result = storage.StorageCommitResult("unknown", reason="storage_resolution_unconfirmed")
        result = self._finish(candidate, result)
        if candidate.phase == "handoff" and result.status in {"not_committed", "conflict"}:
            return self._retry_handoff(replace(candidate, sealed=True), attempt)
        return result

    def retire_exhausted(
        self, run_id: str | None = None, *, all_scopes: bool = False
    ) -> tuple[tuple[Submission, storage.StorageCommitResult], ...]:
        """Perform one bounded final check on expired handoffs and retire unresolved entries."""
        settled: list[tuple[Submission, storage.StorageCommitResult]] = []
        for candidate in self.unconfirmed():
            if candidate.phase != "handoff" or not _ack_expired(candidate.ack_deadline):
                continue
            if not all_scopes and candidate.request.scope.run_id != run_id:
                continue
            result = self._settle_expired_handoff(candidate)
            if result is not None:
                settled.append((candidate, result))
        return tuple(settled)

    def _probe_expired_handoff(self, candidate: Submission) -> storage.StorageCommitResult:
        timeout_s = min(
            _EXPIRED_HANDOFF_RESOLVE_TIMEOUT_S,
            self._runtime._scene_profile.call_timeout_s,
        )
        try:
            with self.use_storage():
                result = self._runtime._storage.resolve_commit(
                    candidate.request.scope, candidate.request.commit_id, timeout_s=timeout_s
                )
        except Exception:
            result = storage.StorageCommitResult("unknown", reason="storage_resolution_unconfirmed")
        return self._finish(candidate, result)

    def _record_retired_handoff(self, candidate: Submission, *, reason: str, sealed: bool) -> None:
        commit_id = candidate.request.commit_id
        refs = candidate.references or tuple(item.reference for item in candidate.request.handoffs)
        with self._original_lock:
            popped = self._pending.pop(commit_id, None)
            if popped is not None:
                self._retired_unresolved.append(
                    RetiredHandoff(commit_id, candidate.request.scope, refs, reason, sealed)
                )
        if popped is None:
            return
        self._runtime._control.abandoned.degraded(
            self._runtime.runtime_instance_id, "delivery_handoff", commit_id, reason
        )
        _LOGGER.warning(
            "Retired exhausted delivery handoff commit after ACK save deadline expiry.",
            extra=structured_log_extra(
                runtime_instance_id=self._runtime.runtime_instance_id,
                run_id=candidate.request.scope.run_id,
                commit_id=commit_id,
                reason=reason,
            ),
        )

    def _settle_expired_handoff(self, candidate: Submission) -> storage.StorageCommitResult | None:
        commit_id = candidate.request.commit_id
        with self._original_lock:
            if commit_id in self._active or self._pending.get(commit_id) != candidate:
                return None
            self._active.add(commit_id)
        try:
            if not candidate.sealed:
                result = self._probe_expired_handoff(candidate)
                if result.status == "committed":
                    return result
                sealed = result.status in {"not_committed", "conflict"}
                reason = f"ack_save_deadline_expired:{result.status}"
            else:
                sealed, reason = True, "ack_save_deadline_expired"
            self._record_retired_handoff(candidate, reason=reason, sealed=sealed)
            return storage.StorageCommitResult("not_committed", reason="ack_save_deadline_expired")
        finally:
            with self._original_lock:
                self._active.discard(commit_id)

    def retired_unresolved(self) -> tuple[RetiredHandoff, ...]:
        """Return bounded audit records of expired handoff commits retired from pending."""
        with self._original_lock:
            return tuple(self._retired_unresolved)

    def _retry_handoff(
        self, candidate: Submission, deadline: Deadline
    ) -> storage.StorageCommitResult:
        """Carry the same real receipt across sealed physical IDs, never across budgets."""
        try:
            with self.use_storage():
                rebuilt: list[storage.HandoffUpdate] = []
                for update in candidate.request.handoffs:
                    current = self._runtime._storage.read(
                        candidate.request.scope,
                        storage.ReadHandoff(update.reference, update.receiver_id),
                        timeout_s=deadline.remaining(),
                    ).value
                    if (
                        not isinstance(current, storage.HandoffProgress)
                        or current.reference != update.reference
                        or current.receiver_id != update.receiver_id
                    ):
                        return storage.StorageCommitResult("unknown", reason="handoff_unconfirmed")
                    if (current.started_at, current.deadline_at, current.attempt_limit) != (
                        update.started_at,
                        update.deadline_at,
                        update.attempt_limit,
                    ):
                        raise ValueError("The held receipt cannot change original handoff budgets.")
                    if _already_applied(current, update):
                        continue
                    rebuilt.append(
                        replace(
                            update,
                            expected_revision=current.revision,
                            attempts=max(update.attempts, current.attempts),
                        )
                    )
                if not rebuilt and not candidate.request.handoff_acks:
                    # Every returned receipt is already proven in storage.
                    with self._original_lock:
                        self._pending.pop(candidate.request.commit_id, None)
                    return storage.StorageCommitResult(
                        "not_committed", reason="already_transferred"
                    )
                deadline.remaining()
                return self.submit(
                    replace(
                        candidate.request,
                        commit_id=f"delivery:handoff:{uuid4().hex}",
                        handoffs=tuple(rebuilt),
                    ),
                    "handoff",
                    deadline=deadline,
                    previous=candidate,
                )
        except TimeoutError:
            return storage.StorageCommitResult("unknown", reason="ack_save_deadline_expired")

    def unconfirmed(self) -> tuple[Submission, ...]:
        """Include retained real receipts whose physical ID is already sealed absent."""
        with self._original_lock:
            return tuple(self._pending.values())

    def ack_retry_exhausted(self, run_id: str | None) -> bool:
        """An ACK past its save deadline cannot fund another worker."""
        for candidate in self.unconfirmed():
            if candidate.request.scope.run_id != run_id or candidate.ack_deadline is None:
                continue
            try:
                candidate.ack_deadline.remaining()
            except TimeoutError:
                return True
        return False

    def _finish(
        self, candidate: Submission, result: storage.StorageCommitResult
    ) -> storage.StorageCommitResult:
        if not isinstance(result, storage.StorageCommitResult) or result.status not in {
            "committed",
            "conflict",
            "unknown",
            "not_committed",
        }:
            result = storage.StorageCommitResult("unknown", reason="invalid_commit_result")
        if result.status == "committed":
            receipt = result.receipt
            if (
                receipt is None
                or receipt.commit_id != candidate.request.commit_id
                or receipt.content_digest != storage.storage_commit_digest(candidate.request)
            ):
                result = storage.StorageCommitResult("unknown", reason="invalid_original_receipt")
            elif candidate.phase == "handoff":
                expected = tuple(
                    storage.HandoffProgress(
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
                returned = {
                    (ack.run_id, ack.receiver_id): ack.acked_seq for ack in receipt.handoff_acks
                }
                if (
                    receipt.revisions
                    or receipt.handoffs != expected
                    or set(returned) != set(acks)
                    or any(returned[key] < value for key, value in acks.items())
                ):
                    result = storage.StorageCommitResult(
                        "unknown", reason="invalid_handoff_receipt"
                    )
            elif candidate.phase == "runtime":
                (expected_scope,) = candidate.request.expected_revisions
                before = expected_scope.revision
                expected_after = (
                    None if before is None else (before + 1 if receipt.changed else before)
                )
                if before is None or receipt.revisions != (
                    storage.ScopeRevision(None, expected_after),
                ):
                    result = storage.StorageCommitResult(
                        "unknown", reason="invalid_runtime_revision"
                    )
        with self._original_lock:
            if candidate.phase == "handoff" and result.status in {"not_committed", "conflict"}:
                self._pending[candidate.request.commit_id] = replace(candidate, sealed=True)
            elif result.status != "unknown":
                self._pending.pop(candidate.request.commit_id, None)
        if result.status == "committed" and candidate.phase == "runtime":
            for original in candidate.request.originals:
                self.discard_runtime_original(original.reference)
        return result


def _already_applied(current: storage.HandoffProgress, update: storage.HandoffUpdate) -> bool:
    """Prove a rebuilt receipt is already reflected by current durable handoff facts."""
    if current.terminal_reason is not None or update.terminal_reason is not None:
        return (
            current.terminal_reason == update.terminal_reason
            and current.status == update.status
            and current.attempts >= update.attempts
        )
    if current.status in {"durable", "confirmed"}:
        return current.status == update.status or update.status in {"durable", "confirmed"}
    return (
        current.status == update.status
        and current.attempts >= update.attempts
        and current.error == update.error
    )
