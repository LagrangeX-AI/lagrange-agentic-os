"""Bounded in-memory ownership of original observations before durable handoff."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Condition, Thread
from time import monotonic

from opentelemetry.context import Context
from runtime_trace import TraceContext, extract, run_with

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.runtime.threads import start_tracked_thread
from lagrange_os.world_state.contracts import ObservationReceiver
from lagrange_os.world_state.observation import Observation, ObservationContext, ObservationReceipt


@dataclass(frozen=True)
class ObservationAttempt:
    """One transport call, without payloads, exception messages or credentials."""

    elapsed_s: float
    status: str
    error_code: str | None
    retryable: bool
    effect_unknown: bool | None
    prerequisite: str | None


@dataclass(frozen=True)
class PendingObservation:
    """An immutable view of one original item still blocking a clean drain."""

    event_id: str
    context: ObservationContext
    device_id: str
    state_group: str
    source_kind: str
    source_generation: str
    source_sequence: int | None
    sampled_at: str
    digest: str
    age_s: float
    attempts_remaining: int
    attempts: tuple[ObservationAttempt, ...]
    prerequisite: str | None
    in_flight: bool


@dataclass
class _PendingObservation:
    observation: Observation
    context: ObservationContext
    receipt: ObservationReceipt
    digest: str
    attempt_limit: int
    attempts: int = 0
    not_before: float = 0.0
    waiting_for_runtime: bool = False
    admitted: float = field(default_factory=monotonic)
    history: list[ObservationAttempt] = field(default_factory=list)
    in_flight: bool = False

    def snapshot(self, now: float) -> PendingObservation:
        """Copy only the original identity and bounded delivery evidence."""
        item = self.observation
        return PendingObservation(
            item.event_id,
            self.context,
            item.device_id,
            item.state_group,
            item.source.kind,
            item.source_generation,
            item.source_sequence,
            item.sampled_at,
            self.digest,
            now - self.admitted,
            self.attempt_limit - self.attempts,
            tuple(self.history),
            self.receipt.prerequisite,
            self.in_flight,
        )

    def apply_receipt(self, receipt: ObservationReceipt) -> bool:
        """Record the reply and return whether it resolves this original."""
        self.receipt = receipt
        if receipt.status != "rejected" or receipt.prerequisite is not None:
            return receipt.status == "durable"
        # A contradictory refusal stays visible but does not authorize another send.
        self.attempt_limit = self.attempts
        error = receipt.error
        return (
            error is not None
            and not error.retryable
            and error.details.get("effect_unknown", False) is False
        )

    def record(self, receipt: ObservationReceipt, elapsed_s: float) -> None:
        """Preserve uncertainty rather than inferring refusal from a timeout."""
        error = receipt.error
        effect = error.details.get("effect_unknown") if error else None
        self.history.append(
            ObservationAttempt(
                elapsed_s,
                receipt.status,
                error.code if error else None,
                error.retryable if error else False,
                effect if type(effect) is bool else None,
                receipt.prerequisite,
            )
        )


@dataclass(frozen=True)
class _CompletedObservation:
    receipt: ObservationReceipt
    digest: str


class RuntimeObservationDelivery:
    """Own a bounded queue and one tracked sender for this Runtime.

    Admission is memory-only. The same immutable pair is retried after lost ACKs
    or missing prerequisites. Closing seals admission; pending items and in-flight
    calls remain owned and visible. No Run advancement or device stop depends on
    this queue. Once a sealed queue drains, the sender wakes Runtime cleanup
    after it has released the receiver.
    """

    def __init__(
        self,
        receiver: ObservationReceiver,
        *,
        runtime_is_bound: Callable[[], bool],
        capacity: int = 128,
        max_attempts: int = 3,
        retry_delay_s: float = 0.05,
        call_timeout_s: float = 30.0,
        on_drained: Callable[[], None] | None = None,
    ) -> None:
        if (
            type(call_timeout_s) not in {int, float}
            or not math.isfinite(call_timeout_s)
            or call_timeout_s <= 0
        ):
            raise ValueError("Observation I/O timeout must be positive and finite.")
        self._call_timeout_s = call_timeout_s
        if (
            capacity < 1
            or max_attempts < 1
            or not math.isfinite(retry_delay_s)
            or retry_delay_s <= 0
        ):
            raise ValueError("Observation delivery bounds must be positive.")
        self._receiver = receiver
        self._runtime_is_bound = runtime_is_bound
        self._on_drained = on_drained
        self._capacity = capacity
        self._max_attempts = max_attempts
        self._retry_delay_s = retry_delay_s
        self._condition = Condition()
        self._pending: dict[str, _PendingObservation] = {}
        self._receipts: dict[str, _CompletedObservation] = {}
        self._closed = False
        self._drain_deadline: float | None = None
        self._thread: Thread | None = None
        self._binding_generation = 0

    def submit(self, observation: Observation, context: ObservationContext) -> ObservationReceipt:
        """Accept one original pair or reject it without dropping older items.

        Idempotency compares business content without trace carrier; a repeat
        keeps the first carrier and never refreshes sampling time or identity.
        This method performs no external I/O and never waits for the sender.
        """
        digest = _item_digest(observation, context)
        with self._condition:
            previous = self._pending.get(observation.event_id) or self._receipts.get(
                observation.event_id
            )
            if previous is not None:
                if previous.digest != digest:
                    return _rejected(observation.event_id, "identity_conflict")
                return previous.receipt
            if self._closed:
                return _rejected(observation.event_id, "closed")
            if len(self._pending) >= self._capacity:
                return _rejected(observation.event_id, "backpressure", retryable=True)
            receipt = ObservationReceipt(observation.event_id, "accepted")
            self._pending[observation.event_id] = _PendingObservation(
                observation, context, receipt, digest, self._max_attempts
            )
            self._start_locked()
            self._condition.notify_all()
            return receipt

    def receipt(self, event_id: str) -> ObservationReceipt | None:
        """Read current delivery evidence; old completed receipts may be evicted."""
        with self._condition:
            item = self._pending.get(event_id) or self._receipts.get(event_id)
            return item.receipt if item is not None else None

    def pending(self) -> tuple[ObservationReceipt, ...]:
        """Return the original items whose delivery is still unresolved."""
        with self._condition:
            return tuple(entry.receipt for entry in self._pending.values())

    def delivery_errors(self) -> tuple[StructuredError, ...]:
        """Expose the reasons retained with completed receipts, without a second journal."""
        with self._condition:
            return tuple(
                item.receipt.error
                for item in self._receipts.values()
                if item.receipt.error is not None
            )

    def backlog(self) -> tuple[PendingObservation, ...]:
        """Return a consistent oldest-first snapshot without waking delivery."""
        with self._condition:
            now = monotonic()
            entries = sorted(self._pending.values(), key=lambda entry: entry.admitted)
            return tuple(entry.snapshot(now) for entry in entries)

    def is_running(self) -> bool:
        """Return whether an external delivery may still be using the receiver."""
        with self._condition:
            return self._thread is not None and self._thread.is_alive()

    def close(self, *, remaining_s: float | None = None) -> None:
        """Seal new admission while preserving all accepted items for drain."""
        if remaining_s is not None and (not math.isfinite(remaining_s) or remaining_s < 0):
            raise ValueError("Observation close budget must be finite and nonnegative.")
        with self._condition:
            if not self._closed:
                self._offer_final_attempt_locked()
            self._closed = True
            if remaining_s is not None:
                deadline = monotonic() + remaining_s
                self._drain_deadline = (
                    deadline
                    if self._drain_deadline is None
                    else min(self._drain_deadline, deadline)
                )
            self._condition.notify_all()

    def retry_pending(self) -> None:
        """Wake original retryable items after a prerequisite was confirmed."""
        with self._condition:
            self._wake_originals_locked()
            self._start_locked()
            self._condition.notify_all()

    def drain(self, timeout_s: float) -> tuple[ObservationReceipt, ...]:
        """Retry originals within a caller budget, retaining any unresolved items.

        Repeated drain resumes original ownership. A stuck provider can outlive
        the budget and is reported by is_running; it is never invoked twice
        concurrently or discarded to make cleanup appear complete.
        """
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("Observation drain timeout must be finite and nonnegative.")
        deadline = monotonic() + timeout_s
        with self._condition:
            if self._closed and self._drain_deadline is None:
                self._drain_deadline = deadline
            self._wake_originals_locked()
            self._start_locked()
            self._condition.notify_all()
            while self._pending and monotonic() < deadline:
                if self._thread is None:
                    break
                self._condition.wait(deadline - monotonic())
            return tuple(entry.receipt for entry in self._pending.values())

    def _wake_originals_locked(self) -> None:
        self._binding_generation += 1
        for entry in self._pending.values():
            # Wake prerequisites without shortening ordinary transport backoff.
            if entry.waiting_for_runtime or entry.receipt.prerequisite is not None:
                entry.not_before = 0.0
            entry.waiting_for_runtime = False

    def _offer_final_attempt_locked(self, context: ObservationContext | None = None) -> None:
        """One reserve attempt after sealing or a later durable receipt in the same scope."""
        for entry in self._pending.values():
            receipt = entry.receipt
            if (
                entry.attempts == entry.attempt_limit == self._max_attempts
                and (context is None or entry.context == context)
                and receipt.status == "pending"
                and receipt.prerequisite is None
                and receipt.error is not None
                and receipt.error.retryable
                # An unknown ACK can only be reconciled by the same immutable event.
                # A missing effect classification is not a valid transport receipt.
                and type(receipt.error.details.get("effect_unknown")) is bool
            ):
                entry.attempt_limit += 1
                entry.not_before = 0.0

    def _start_locked(self) -> None:
        eligible = any(
            item.attempts < item.attempt_limit and not item.waiting_for_runtime
            for item in self._pending.values()
        )
        if self._thread is not None or not eligible or not self._may_deliver_locked():
            return

        def register(thread: Thread) -> None:
            self._thread = thread

        def failed(exc: BaseException) -> None:
            self._thread = None
            error = StructuredError(
                "world_state.observation.sender_unavailable",
                "Observation sender could not start; original items remain owned.",
                retryable=True,
                details={"exception_type": type(exc).__name__},
            )
            for entry in self._pending.values():
                entry.receipt = ObservationReceipt(entry.observation.event_id, "pending", error)

        start_tracked_thread(
            target=self._run,
            name="runtime-observations",
            register=register,
            on_start_failed=failed,
            daemon=True,
        )

    def _run(self) -> None:
        try:
            self._deliver_pending()
        finally:
            with self._condition:
                self._thread = None
                self._condition.notify_all()
                if any(item.attempts < item.attempt_limit for item in self._pending.values()):
                    self._start_locked()
                notify = self._on_drained if self._closed and not self._pending else None
            if notify is not None:
                notify()

    def _deliver_pending(self) -> None:
        while True:
            with self._condition:
                if not self._may_deliver_locked():
                    return
                candidates = tuple(
                    item
                    for item in self._pending.values()
                    if item.attempts < item.attempt_limit and not item.waiting_for_runtime
                )
                if not candidates:
                    return
                now = monotonic()
                entry = next((item for item in candidates if item.not_before <= now), None)
                if entry is None:
                    deadline = min(item.not_before for item in candidates)
                    if self._closed and self._drain_deadline is not None:
                        deadline = min(deadline, self._drain_deadline)
                    self._condition.wait(max(0.0, deadline - now))
                    continue
                binding_generation = self._binding_generation
                entry.in_flight = True
            receipt, attempted = self._deliver(entry)
            with self._condition:
                entry.in_flight = False
                if attempted:
                    entry.record(receipt, monotonic() - now)
                    entry.attempts += 1
                else:
                    entry.waiting_for_runtime = binding_generation == self._binding_generation
                event_id = entry.observation.event_id
                self._pending.pop(event_id)
                if entry.apply_receipt(receipt):
                    if receipt.status == "durable":
                        self._offer_final_attempt_locked(entry.context)
                    self._receipts[event_id] = _CompletedObservation(receipt, entry.digest)
                    while len(self._receipts) > self._capacity:
                        self._receipts.pop(next(iter(self._receipts)))
                else:
                    entry.not_before = monotonic() + self._retry_delay_s
                    # Rotate rather than let one unavailable device starve others.
                    self._pending[event_id] = entry
                    if self._closed and attempted:
                        # close() may have sealed the queue while the final call was in flight.
                        self._offer_final_attempt_locked(entry.context)
                self._condition.notify_all()

    def _may_deliver_locked(self) -> bool:
        return not self._closed or (
            self._drain_deadline is not None and monotonic() < self._drain_deadline
        )

    def _deliver(self, entry: _PendingObservation) -> tuple[ObservationReceipt, bool]:
        event_id = entry.observation.event_id
        try:
            if not self._runtime_is_bound():
                return ObservationReceipt(event_id, "pending", prerequisite="runtime"), False
            # Each original message restores its own context, including retries;
            # an empty carrier clears any previous worker/connection context.
            try:
                source_trace = extract(entry.observation.trace_context)
            except Exception:  # noqa: BLE001 - diagnostic decoding cannot reject an observation.
                source_trace = TraceContext(Context())
            receipt = run_with(
                source_trace,
                self._receiver.record_observation,
                entry.observation,
                context=entry.context,
                timeout_s=self._call_remaining(),
            )
        except Exception as exc:  # noqa: BLE001 - provider boundary retains unknown effect.
            return ObservationReceipt(
                event_id,
                "pending",
                StructuredError(
                    "world_state.observation.delivery_unknown",
                    "Observation delivery is unresolved; original item remains owned.",
                    retryable=True,
                    details={"exception_type": type(exc).__name__},
                ),
            ), True
        if not isinstance(receipt, ObservationReceipt) or receipt.event_id != event_id:
            return ObservationReceipt(
                event_id,
                "pending",
                StructuredError(
                    "world_state.observation.invalid_receipt",
                    "Observation acknowledgement does not identify the original item.",
                ),
            ), True
        # The provider can still be awaiting the current instance after a local restore.
        return receipt, not (receipt.status == "pending" and receipt.prerequisite == "runtime")

    def _call_remaining(self) -> float:
        """Tighten a real receiver call by any active original drain deadline."""
        with self._condition:
            timeout_s = self._call_timeout_s
            if self._drain_deadline is not None:
                timeout_s = min(timeout_s, self._drain_deadline - monotonic())
        if timeout_s <= 0:
            raise TimeoutError("Observation drain deadline expired before transport admission.")
        return timeout_s


def _item_digest(observation: Observation, context: ObservationContext) -> str:
    business = to_json_dict(observation)
    business.pop("trace_context")
    return stable_json_hash({"observation": business, "context": to_json_dict(context)})


def _rejected(event_id: str, reason: str, *, retryable: bool = False) -> ObservationReceipt:
    return ObservationReceipt(
        event_id,
        "rejected",
        StructuredError(
            f"world_state.observation.{reason}",
            f"Observation admission rejected: {reason}.",
            retryable=retryable,
        ),
    )
