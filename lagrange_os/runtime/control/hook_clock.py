"""Finite process-local budget accounting for a tree of checkpoint holds."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from threading import Timer

    from lagrange_os.runtime.control.hook_state import HookState, HookTree


@dataclass
class HookClock:
    """The one pending absolute credit and the last confirmed Run deadline projections."""

    deadlines: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    observed: dict[str, tuple[str | None, int]] = field(default_factory=dict)
    waiting_release: set[str] = field(default_factory=set)
    pending: tuple[int, float] | None = None
    publishing: bool = False
    cap_timer: tuple[float, Timer] | None = None
    retry_timer: tuple[int, Timer] | None = None
    retry_armed: bool = False
    retry_count: int = 0
    retry_until: float | None = None
    version: int = 0


def reconcile_clock(state: HookState, tree: HookTree, sampled: float) -> None:
    """Start or finish a bounded freeze under the caller's control lock."""
    clock = tree.clock
    cap = _eligible_cap(state, tree, sampled)
    if tree.frozen_since is None:
        if cap is not None and clock.pending is None:
            tree.frozen_since = sampled
            tree.freeze_cap = cap
            tree.changed()
        return
    if cap is not None and tree.freeze_cap is not None and sampled < tree.freeze_cap:
        tree.freeze_cap = cap
        return
    assert tree.freeze_cap is not None
    delta = max(0.0, min(sampled, tree.freeze_cap) - tree.frozen_since)
    tree.frozen_since = None
    tree.freeze_cap = None
    if delta:
        clock.pending = clock.version + 1, tree.credited + delta
    tree.changed()


def remaining_durations(tree: HookTree, sampled: float) -> dict[str, float]:
    """Compute remaining effective time for current Runs from confirmed clock projections."""
    durations = {}
    since, cap = tree.frozen_since, tree.freeze_cap
    in_progress = (
        max(0.0, min(sampled, cap) - since) if since is not None and cap is not None else 0.0
    )
    for run_id, (soft, hard) in tree.clock.deadlines.items():
        if run_id not in tree.run_ids:
            continue
        pending_delta = 0.0
        pending = tree.clock.pending
        if pending is not None and tree.clock.observed[run_id][1] < pending[0]:
            pending_delta = pending[1] - tree.credited
        deadlines = [
            value
            for value in (soft + pending_delta + in_progress if soft is not None else None, hard)
            if value is not None
        ]
        if deadlines:
            durations[run_id] = max(0.0, min(deadlines) - sampled)
    return durations


def _eligible_cap(state: HookState, tree: HookTree, sampled: float) -> float | None:
    if not state.allow_freeze or tree.active_operations or tree.expired:
        return None
    holds = [hold for c in tree.checkpoints.values() for hold in c.holds.values()]
    if not holds or any(h.freeze_deadline is None or h.freeze_deadline <= sampled for h in holds):
        return None
    for run_id in tree.run_ids:
        local = state.owner.find_snapshot(run_id)
        if (
            local is None
            or local.blocked
            or local.closing
            or local.ending_requested
            or local.unflushed_local_guards
        ):
            return None
        if run_id not in tree.clock.deadlines or not local.execution_admitted:
            return None
        soft, hard = tree.clock.deadlines[run_id]
        if hard is not None and hard <= sampled:
            return None
        if tree.frozen_since is None and soft is not None and soft <= sampled:
            return None
        if run_id in tree.waiting_parents:
            continue
        candidate = tree.checkpoints.get(run_id)
        if candidate is None or not candidate.holds or candidate.key[1] != local.generation:
            return None
    return min(h.freeze_deadline for h in holds if h.freeze_deadline is not None)


@dataclass(frozen=True)
class ExpiredSoftDeadline:
    """One active Run whose unfrozen soft deadline elapsed during clock reconciliation."""

    run_id: str
    due_at: str
    generation: int
    budget_version: int


@dataclass(frozen=True)
class ClockProjection:
    """Immutable timer deadline, optional credit publication, and elapsed soft deadlines."""

    cap: float | None
    timer_changed: bool
    credit: tuple[int, float] | None
    expired_soft: tuple[ExpiredSoftDeadline, ...] = ()


def _expired_soft_deadlines(
    state: HookState, tree: HookTree, sampled: float
) -> tuple[ExpiredSoftDeadline, ...]:
    if tree.expired or tree.frozen_since is not None or tree.clock.pending is not None:
        return ()
    expired: list[ExpiredSoftDeadline] = []
    for run_id in sorted(tree.run_ids):
        local = state.owner.find_snapshot(run_id)
        if (
            local is None
            or local.closing
            or local.terminal is not None
            or local.ending_requested
            or not local.execution_admitted
        ):
            continue
        deadlines = tree.clock.deadlines.get(run_id)
        observed = tree.clock.observed.get(run_id)
        if deadlines is None or observed is None:
            continue
        soft, _ = deadlines
        due_at, version = observed
        if soft is not None and due_at is not None and soft <= sampled:
            expired.append(ExpiredSoftDeadline(run_id, due_at, local.generation, version))
    return tuple(expired)


class HookClockControl:
    """Publish and compare monotonic deadline projections under RuntimeControl."""

    def __init__(self, state: HookState) -> None:
        self.state = state

    def observe(
        self,
        run_id: str,
        due: str | None,
        version: int,
        deadlines: tuple[float | None, float | None],
    ) -> None:
        """Replace only the current or a newer confirmed pair of deadline baselines."""
        state = self.state
        with state.owner._lock:
            local = state.owner.find_snapshot(run_id)
            tree = state.trees.get(local.root_run_id) if local else None
            if tree is None:
                return
            previous = tree.clock.observed.get(run_id)
            if previous is None or previous[1] <= version:
                tree.clock.observed[run_id] = due, version
                tree.clock.deadlines[run_id] = deadlines

    def is_blocked_locked(self, run_id: str, due_at: str, version: int) -> bool:
        """Check soft-deadline exclusion while the caller already holds RuntimeControl._lock."""
        run = self.state.owner._state.runs.get(run_id)
        tree = self.state.trees.get(run.root_id) if run is not None else None
        if tree is None:
            return False
        pending = tree.clock.pending
        return (
            tree.clock.observed.get(run_id) != (due_at, version)
            or tree.frozen_since is not None
            or (pending is not None and pending[0] > version)
        )

    def blocked(self, run_id: str, due_at: str, version: int) -> bool:
        """Exclude old deadline callbacks during a freeze or an unconfirmed credit."""
        with self.state.owner._lock:
            return self.is_blocked_locked(run_id, due_at, version)

    def project(self, root_id: str, sampled: float) -> ClockProjection | None:
        """Reconcile the clock and claim the sole pending credit publisher."""
        state = self.state
        with state.owner._lock:
            tree = state.trees.get(root_id)
            if tree is None:
                return None
            reconcile_clock(state, tree, sampled)
            credit = tree.clock.pending if not tree.clock.publishing else None
            if credit is not None:
                tree.clock.publishing = True
            timer = tree.clock.cap_timer
            current_cap = timer[0] if timer is not None else None
            expired_soft = _expired_soft_deadlines(state, tree, sampled)
            return ClockProjection(
                tree.freeze_cap, current_cap != tree.freeze_cap, credit, expired_soft
            )

    def replace_cap_timer(
        self, root_id: str, cap: float | None, timer: Timer | None
    ) -> tuple[Timer | None, bool]:
        """Swap timer identities only if the proposed cap still describes this clock."""
        with self.state.owner._lock:
            tree = self.state.trees.get(root_id)
            if tree is None or tree.freeze_cap != cap:
                return None, False
            previous = tree.clock.cap_timer
            if previous is not None and previous[0] == cap:
                return None, False
            tree.clock.cap_timer = (cap, timer) if cap is not None and timer is not None else None
            return previous[1] if previous else None, timer is not None

    def published(self, root_id: str, *, confirmed: bool) -> tuple[tuple[str, ...], Timer | None]:
        """Retain the original credit or admit only after confirmed publication."""
        state = self.state
        with state.owner._lock:
            tree = state.trees[root_id]
            clock = tree.clock
            assert clock.publishing and clock.pending is not None
            clock.publishing = False
            if not confirmed:
                return (), None
            clock.version, tree.credited = clock.pending
            clock.pending = None
            clock.retry_armed = False
            clock.retry_count = 0
            clock.retry_until = None
            stale_retry = clock.retry_timer[1] if clock.retry_timer is not None else None
            clock.retry_timer = None
            waiting = tuple(clock.waiting_release)
            clock.waiting_release.clear()
            tree.changed()
            return waiting, stale_retry

    def reserve_retry(
        self, root_id: str, version: int, sampled: float, *, limit: int, timeout_s: float
    ) -> bool:
        """Retain at most one finite retry of the original lost budget receipt."""
        with self.state.owner._lock:
            tree = self.state.trees.get(root_id)
            if (
                tree is None
                or self.state.owner.is_closing
                or tree.clock.pending is None
                or tree.clock.pending[0] != version
            ):
                return False
            clock = tree.clock
            if clock.retry_until is None:
                clock.retry_until = sampled + timeout_s
            if clock.retry_armed or clock.retry_count >= limit or sampled >= clock.retry_until:
                return False
            clock.retry_count += 1
            clock.retry_armed = True
            return True

    def replace_retry_timer(
        self, root_id: str, version: int, timer: Timer | None
    ) -> tuple[Timer | None, bool]:
        """Attach one retry timer only while its reserved retry and Runtime remain live."""
        with self.state.owner._lock:
            tree = self.state.trees.get(root_id)
            if tree is None:
                return None, False
            clock = tree.clock
            previous = clock.retry_timer[1] if clock.retry_timer is not None else None
            if (
                timer is None
                or self.state.owner.is_closing
                or clock.pending is None
                or clock.pending[0] != version
                or not clock.retry_armed
            ):
                clock.retry_timer = None
                if (
                    self.state.owner.is_closing
                    or clock.pending is None
                    or clock.pending[0] != version
                ):
                    clock.retry_armed = False
                return previous, False
            clock.retry_timer = (version, timer)
            return previous, True

    def consume_retry(self, root_id: str, version: int, sampled: float) -> bool:
        """Reject late retry callbacks after receipt confirmation, expiry or tree retirement."""
        with self.state.owner._lock:
            tree = self.state.trees.get(root_id)
            if (
                tree is None
                or self.state.owner.is_closing
                or tree.clock.pending is None
                or tree.clock.pending[0] != version
            ):
                return False
            clock = tree.clock
            if not clock.retry_armed:
                return False
            clock.retry_armed = False
            if clock.retry_timer is not None and clock.retry_timer[0] == version:
                clock.retry_timer = None
            return clock.retry_until is not None and sampled < clock.retry_until

    def pending_roots(self) -> tuple[str, ...]:
        """List trees with an unconfirmed frozen credit that has no active publisher."""
        with self.state.owner._lock:
            return tuple(
                root_id
                for root_id, tree in self.state.trees.items()
                if tree.clock.pending is not None and not tree.clock.publishing
            )

    def wait_for_credit(self, root_id: str, run_id: str) -> bool:
        """Retain a released Run if its new canonical budget is still pending."""
        with self.state.owner._lock:
            tree = self.state.trees.get(root_id)
            if tree is None:
                return True
            if tree.clock.pending is not None:
                tree.clock.waiting_release.add(run_id)
                return True
            return False
