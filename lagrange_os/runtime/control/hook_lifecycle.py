"""Local tree membership, scoped ready notifications and credential retirement."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING, Mapping

from lagrange_os.extensions.hooks import PauseCheckpointRef
from lagrange_os.runtime.control.hook_clock import reconcile_clock

if TYPE_CHECKING:
    from threading import Timer

    from lagrange_os.runtime.control.hook_state import Candidate, HookState


class HookLifecycle:
    """Own membership and timer identities at the original Run authority boundary."""

    def __init__(self, state: HookState) -> None:
        self.state = state

    def start(self, run_id: str) -> tuple[str, Mapping[str, str]] | None:
        """Record this allocated Run once before handing off its first business ticket."""
        state = self.state
        with state.owner._lock:
            root_id = state.owner._run(run_id).root_id
            tree = state.trees[root_id]
            if run_id in tree.run_ids:
                return None
            tree.run_ids.add(run_id)
            tree.changed()
            for hook_id, ref in tree.presets.items():
                state.start_refs[(run_id, hook_id)] = ref
            return root_id, tree.presets.copy()

    def finished_start_callback(self, run_id: str, hook_id: str) -> None:
        """Release the original preset only after the started callback actually exits."""
        with self.state.owner._lock:
            self.state.start_refs.pop((run_id, hook_id), None)

    def parent_wait(self, run_id: str, waiting: bool) -> tuple[str, bool, bool]:
        """Record whether independent parent progression is currently possible."""
        state = self.state
        with state.owner._lock:
            root_id = state.owner._run(run_id).root_id
            tree = state.trees[root_id]
            local = state.owner.snapshot(run_id)
            if local.unflushed_local_guards:
                return root_id, False, False
            if waiting:
                tree.waiting_parents.add(run_id)
            else:
                tree.waiting_parents.discard(run_id)
            before = tree.revision
            reconcile_clock(state, tree, monotonic())
            return root_id, True, before != tree.revision

    def idle_timers(self, candidate: Candidate) -> tuple[tuple[str, PauseCheckpointRef], ...]:
        """Capture current immutable idle timer credentials before timer construction."""
        with self.state.owner._lock:
            return tuple(
                (key, h.ref)
                for key, h in candidate.holds.items()
                if h.ref.idle_deadline_monotonic is not None
            )

    def install_idle_timer(self, key: str, ref: PauseCheckpointRef, timer: Timer) -> bool:
        """Reserve a timer only for a still-live credential under the same control lock."""
        with self.state.owner._lock:
            found = self.state.owned(key, ref.run_id, ref.hold_token, ref.control_generation)
            if found is None or ref.hold_token in found[0].idle_timers:
                return False
            found[0].idle_timers[ref.hold_token] = timer
            return True

    def reap(self, root_id: str) -> tuple[tuple[str, ...], tuple[Timer, ...], bool]:
        """Remove invalid candidates and retain active timer identities under one lock."""
        state = self.state
        with state.owner._lock:
            tree = state.trees.get(root_id)
            if tree is None:
                return (), (), False
            removed = [
                run_id
                for run_id, candidate in tree.checkpoints.items()
                if not state.live(run_id, candidate.key[1]) or tree.expired
            ]
            for run_id in removed:
                del tree.checkpoints[run_id]
            if removed:
                tree.changed()
            active_tokens = frozenset(
                h.ref.hold_token for c in tree.checkpoints.values() for h in c.holds.values()
            )
            obsolete = tree.idle_timers.keys() - active_tokens
            timers = [tree.idle_timers.pop(token) for token in obsolete]
            retry = tree.clock.retry_timer
            if retry is not None and (
                state.owner.is_closing
                or tree.clock.pending is None
                or retry[0] != tree.clock.pending[0]
            ):
                tree.clock.retry_timer = None
                tree.clock.retry_armed = False
                timers.append(retry[1])
            return tuple(removed), tuple(timers), tree.expired

    def terminal(self, run_id: str, root_id: str) -> bool:
        """Remove one terminal Run without retiring its live siblings."""
        state = self.state
        with state.owner._lock:
            tree = state.trees.get(root_id)
            if tree is None or run_id not in tree.run_ids:
                return False
            tree.run_ids.remove(run_id)
            tree.waiting_parents.discard(run_id)
            tree.clock.deadlines.pop(run_id, None)
            tree.clock.observed.pop(run_id, None)
            tree.changed()
            return True
