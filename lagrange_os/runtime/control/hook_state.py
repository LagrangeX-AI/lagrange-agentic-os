"""Process-local checkpoint ownership in the RuntimeControl synchronization domain."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from time import monotonic
from typing import TYPE_CHECKING, Mapping

from lagrange_os.extensions.hooks import (
    BudgetMode,
    HookCapabilities,
    HookDecision,
    HookRequest,
    HookTreeStateSnapshot,
    PauseCheckpointRef,
    PauseDecision,
    ReleaseHoldResult,
    SceneConfigPublishResult,
    TreePolicyAdvanceResult,
)
from lagrange_os.runtime.control.hook_admission import HookAdmission
from lagrange_os.runtime.control.hook_clock import (
    HookClock,
    HookClockControl,
    reconcile_clock,
    remaining_durations,
)
from lagrange_os.runtime.control.hook_lifecycle import HookLifecycle

if TYPE_CHECKING:
    from threading import Timer

    from lagrange_os.runtime.control.controller import RuntimeControl


@dataclass
class Hold:
    """One hook's time-bounded original hold."""

    ref: PauseCheckpointRef
    freeze_deadline: float | None


@dataclass
class Candidate:
    """Accepted immutable input and the individual holds installed on it."""

    key: tuple[str, int, str, int]
    request: HookRequest
    raw: Mapping[str, object] = field(default_factory=dict)
    summary: Mapping[str, object] = field(default_factory=dict)
    holds: dict[str, Hold] = field(default_factory=dict)


@dataclass
class HookTree:
    """Volatile filter versions and original admissions, owned by a single Root."""

    root_id: str
    presets: dict[str, str]
    run_ids: set[str] = field(default_factory=set)
    policy: dict[str, int] = field(default_factory=dict)
    checkpoints: dict[str, Candidate] = field(default_factory=dict)
    idle_timers: dict[str, Timer] = field(default_factory=dict)
    revision: int = 0
    event_seq: int = 0
    expired: bool = False
    waiting_parents: set[str] = field(default_factory=set)
    active_operations: set[tuple[str, str]] = field(default_factory=set)
    frozen_since: float | None = None
    freeze_cap: float | None = None
    credited: float = 0.0
    clock: HookClock = field(default_factory=HookClock)

    def changed(self) -> None:
        """Advance the versions observed by CAS clients and lifecycle subscribers."""
        self.revision += 1
        self.event_seq += 1


class HookState:
    """Verify complete final decisions and hold credentials under the sole control lock."""

    def __init__(
        self,
        owner: RuntimeControl,
        capabilities: Mapping[str, HookCapabilities],
        *,
        allow_freeze: bool,
        max_freeze_s: float,
    ) -> None:
        self.owner = owner
        self.capabilities = capabilities
        self.allow_freeze = allow_freeze
        self.max_freeze_s = max_freeze_s
        self.presets: dict[str, str] = {}
        self.versions: dict[str, int] = {}
        self.trees: dict[str, HookTree] = {}
        self.start_refs: dict[tuple[str, str], str] = {}
        self.admission = HookAdmission(self)
        self.clocks = HookClockControl(self)
        self.lifecycle = HookLifecycle(self)

    def reserve(self, run_id: str, root_id: str) -> tuple[tuple[str, str], ...]:
        """Latch the Root preset while its original start reservation is made."""
        tree = self.trees.setdefault(root_id, HookTree(root_id, self.presets.copy()))
        return tuple(tree.presets.items())

    def operation(self, run_id: str, operation_id: str, *, stopped: bool) -> None:
        """Track confirmed physical and software owners, retaining all unproved stops."""
        with self.owner._lock:
            tree = self.trees.get(self.owner._run(run_id).root_id)
            if tree is None:
                return
            original = run_id, operation_id
            active = original in tree.active_operations
            if active == (not stopped):
                return
            if stopped:
                tree.active_operations.remove(original)
            else:
                tree.active_operations.add(original)
            tree.changed()
            reconcile_clock(self, tree, monotonic())

    def input_changed(self, run_id: str, revision: int) -> None:
        """Revoke stale planning candidates and parent-only waits on a new input."""
        tree = self.trees.get(self.owner._run(run_id).root_id)
        if tree is None:
            return
        tree.waiting_parents.discard(run_id)
        candidate = tree.checkpoints.get(run_id)
        if (
            candidate
            and candidate.request.stage == "before_planning"
            and candidate.key[3] < revision
        ):
            del tree.checkpoints[run_id]
            tree.changed()
        reconcile_clock(self, tree, monotonic())

    def preempt(self, root_id: str) -> None:
        """Settle the original freeze at the exact shared-generation cutoff."""
        tree = self.trees.get(root_id)
        if tree is not None:
            reconcile_clock(self, tree, monotonic())

    def publish(self, hook_id: str, ref: str, version: int) -> SceneConfigPublishResult:
        """Replace the immutable preset reference and version in one decision."""
        if not ref:
            raise ValueError("A preset reference is required.")
        with self.owner._lock:
            current = self.versions.get(hook_id, 0)
            if self.owner.is_closing:
                return SceneConfigPublishResult("closing", current)
            if current != version:
                return SceneConfigPublishResult("version_conflict", current)
            self.presets[hook_id] = ref
            self.versions[hook_id] = current + 1
            retained = {ref}
            retained.update(t.presets[hook_id] for t in self.trees.values() if hook_id in t.presets)
            retained.update(
                value for (_, owner), value in self.start_refs.items() if owner == hook_id
            )
            return SceneConfigPublishResult("published", current + 1, tuple(sorted(retained)))

    def advance(self, hook_id: str, root_id: str, revision: int) -> TreePolicyAdvanceResult:
        """Advance a single hook rule version even when the tree has zero holds."""
        with self.owner._lock:
            tree = self.trees[root_id]
            seq = tree.policy.get(hook_id, 0)
            if tree.revision != revision or self.owner.snapshot(root_id).blocked or tree.expired:
                return TreePolicyAdvanceResult("version_conflict", tree.revision, seq)
            tree.changed()
            tree.policy[hook_id] = seq + 1
            return TreePolicyAdvanceResult("advanced", tree.revision, seq + 1)

    def snapshot(self, hook_id: str, root_id: str) -> HookTreeStateSnapshot:
        """Project only caller-owned credentials and counts of other holders."""
        with self.owner._lock:
            tree = self.trees[root_id]
            sampled = monotonic()
            refs = []
            for run_id, candidate in tree.checkpoints.items():
                hold = candidate.holds.get(hook_id)
                if hold is not None and self.live(run_id, hold.ref.control_generation):
                    others = len(candidate.holds) - 1
                    budget_mode: BudgetMode = (
                        "keep_ticking"
                        if hold.freeze_deadline is not None and hold.freeze_deadline <= sampled
                        else hold.ref.budget_mode
                    )
                    refs.append(
                        replace(
                            hold.ref,
                            waiting_for_other_hooks=bool(others),
                            other_active_hold_count=others,
                            budget_mode=budget_mode,
                        )
                    )
            return HookTreeStateSnapshot(
                root_id,
                tree.revision,
                tree.event_seq,
                tree.policy.get(hook_id, 0),
                tuple(refs),
                tuple(sorted(tree.run_ids)),
                tree.frozen_since is not None,
                tree.credited,
                len(tree.active_operations),
                True,
                remaining_durations(tree, sampled),
            )

    def take_tree_timers_locked(self, tree: HookTree) -> tuple[Timer, ...]:
        """Detach every idle, freeze-cap, and retry timer owned by one tree under Control."""
        timers: list[Timer] = list(tree.idle_timers.values())
        tree.idle_timers.clear()
        if tree.clock.cap_timer is not None:
            timers.append(tree.clock.cap_timer[1])
            tree.clock.cap_timer = None
        if tree.clock.retry_timer is not None:
            timers.append(tree.clock.retry_timer[1])
            tree.clock.retry_timer = None
            tree.clock.retry_armed = False
        return tuple(timers)

    def close(self) -> tuple[Timer, ...]:
        """Detach all tracked hook timers across every tree for lock-free cancellation."""
        with self.owner._lock:
            timers: list[Timer] = []
            for tree in self.trees.values():
                timers.extend(self.take_tree_timers_locked(tree))
            return tuple(timers)

    def live(self, run_id: str, generation: int) -> bool:
        """Test actual local execution authority before using a candidate."""
        local = self.owner.find_snapshot(run_id)
        return bool(
            local
            and local.generation == generation
            and self.owner.execution_permitted(run_id)
            and not local.closing
            and local.terminal is None
            and not local.ending_requested
        )

    def make_hold(
        self,
        hook_id: str,
        request: HookRequest,
        generation: int,
        decision: PauseDecision,
        token: str,
        sampled: float,
    ) -> Hold:
        """Clamp requested budget mode to the independently granted capabilities."""
        caps = self.capabilities[hook_id]
        freeze = decision.max_freeze_s if self.allow_freeze and caps.can_freeze_budget else None
        if freeze is not None and freeze > self.max_freeze_s:
            freeze = None
        idle = decision.idle_timeout_s if caps.can_abort_tree_on_idle else None
        ref = PauseCheckpointRef(
            request.run_id,
            token,
            generation,
            request.stage,
            decision.reason,
            False,
            "freeze_when_tree_paused" if freeze is not None else "keep_ticking",
            idle_deadline_monotonic=sampled + idle if idle is not None else None,
        )
        return Hold(ref, sampled + freeze if freeze is not None else None)

    def install(
        self, candidate: Candidate, decisions: Mapping[str, HookDecision], tokens: Mapping[str, str]
    ) -> None:
        """Install all valid suggestions under the final admission lock."""
        tree = self.trees[candidate.request.root_run_id]
        sampled = monotonic()
        for hook_id, decision in decisions.items():
            if isinstance(decision, PauseDecision):
                candidate.holds[hook_id] = self.make_hold(
                    hook_id, candidate.request, candidate.key[1], decision, tokens[hook_id], sampled
                )
        tree.checkpoints[candidate.request.run_id] = candidate
        if candidate.holds:
            tree.changed()
        reconcile_clock(self, tree, sampled)

    def owned(
        self, hook_id: str, run_id: str, token: str, generation: int
    ) -> tuple[HookTree, Candidate, Hold] | None:
        """Find the exact live caller-owned token while holding the Control lock."""
        if not self.live(run_id, generation):
            return None
        tree = self.trees.get(self.owner._run(run_id).root_id)
        if tree is None or tree.expired:
            return None
        candidate = tree.checkpoints.get(run_id)
        hold = candidate.holds.get(hook_id) if candidate is not None else None
        if candidate is None or hold is None or hold.ref.hold_token != token:
            return None
        return tree, candidate, hold

    def release(self, hook_id: str, run_id: str, token: str, generation: int) -> ReleaseHoldResult:
        """Consume the exact token or atomically claim expiry at the strict deadline."""
        found = self.owned(hook_id, run_id, token, generation)
        if found is None:
            return ReleaseHoldResult("stale_token")
        tree, candidate, hold = found
        if (
            hold.ref.idle_deadline_monotonic is not None
            and monotonic() >= hold.ref.idle_deadline_monotonic
        ):
            tree.expired = True
            reconcile_clock(self, tree, monotonic())
            tree.changed()
            return ReleaseHoldResult("idle_expired")
        del candidate.holds[hook_id]
        reconcile_clock(self, tree, monotonic())
        tree.changed()
        return ReleaseHoldResult("released_waiting_others" if candidate.holds else "released")
