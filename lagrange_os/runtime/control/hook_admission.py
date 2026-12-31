"""Linearization points for candidate reuse and complete multi-hook admission."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Mapping

from lagrange_os.extensions.hooks import HookDecision

if TYPE_CHECKING:
    from lagrange_os.runtime.control.hook_state import Candidate, HookState


@dataclass(frozen=True)
class ReuseCandidate:
    """Return a held candidate, its immutable released input, or a new evaluation."""

    held: bool = False
    admitted: bool = False
    raw: Mapping[str, object] | None = None


class HookAdmission:
    """Compare authority, confirmed facts and evaluated versions in one control decision."""

    def __init__(self, state: HookState) -> None:
        self.state = state

    def previous(self, run_id: str, root_id: str, key: tuple[str, int, str, int]) -> ReuseCandidate:
        """Use an admitted candidate only for its original identity and generation."""
        state = self.state
        with state.owner._lock:
            tree = state.trees[root_id]
            if tree.clock.pending is not None:
                tree.clock.waiting_release.add(run_id)
                return ReuseCandidate(held=True)
            if not tree.expired and self._obsolete_dispatch(run_id, key):
                return ReuseCandidate(admitted=True)
            if not state.live(run_id, key[1]) or tree.expired:
                return ReuseCandidate(held=True)
            previous = tree.checkpoints.get(run_id)
            if previous is None:
                return ReuseCandidate()
            if previous.key == key:
                return ReuseCandidate(bool(previous.holds), True, previous.raw)
            if previous.holds:
                tree.changed()
            del tree.checkpoints[run_id]
            return ReuseCandidate()

    def _obsolete_dispatch(self, run_id: str, key: tuple[str, int, str, int]) -> bool:
        # A surviving sibling's returned proposal still owes its canonical disposition.
        local = self.state.owner.find_snapshot(run_id)
        return (
            key[2] == "before_dispatch"
            and local is not None
            and local.generation != key[1]
            and self.state.live(run_id, local.generation)
        )

    def policy_versions(self, root_id: str) -> dict[str, int]:
        """Read all current rule versions without calling a plugin."""
        with self.state.owner._lock:
            return self.state.trees[root_id].policy.copy()

    def decide(
        self,
        candidate: Candidate,
        votes: Mapping[str, HookDecision],
        tokens: Mapping[str, str],
        *,
        planning_eligible: bool,
    ) -> Literal["yield", "refresh", "reevaluate", "installed", "proceed"]:
        """Revalidate even previous proceed votes before authorizing any action."""
        state = self.state
        run_id = candidate.request.run_id
        with state.owner._lock:
            tree = state.trees[candidate.request.root_run_id]
            local = state.owner.snapshot(run_id)
            if not tree.expired and self._obsolete_dispatch(run_id, candidate.key):
                return "proceed"  # The original admission still rechecks the old generation.
            if not state.live(run_id, candidate.key[1]) or tree.expired:
                return "yield"
            if local.unflushed_local_guards or not planning_eligible:
                return "refresh"
            if any(
                vote.evaluated_policy_seq != tree.policy.get(key, 0) for key, vote in votes.items()
            ):
                return "reevaluate"
            state.install(candidate, votes, tokens)
            return "installed" if candidate.holds else "proceed"
