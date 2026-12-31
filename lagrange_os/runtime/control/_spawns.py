"""Keep child intake attached to its parent until the original Outbox settles."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lagrange_os.runtime.control._state import _ancestor_ids, _member_ids
from lagrange_os.runtime.control.errors import ControlDecisionUnavailable

if TYPE_CHECKING:
    from lagrange_os.runtime.control.controller import RuntimeControl


class ChildSpawnControl:
    """Serialize intake with tree cutoff using only local metadata."""

    def __init__(self, owner: RuntimeControl) -> None:
        self._owner = owner
        self._checking: set[str] = set()

    def registration_open(self, parent_id: str) -> bool:
        """Check irreversible ancestor cutoffs, preserving authorized recovery diagnostics."""
        with self._owner._lock:
            if self._owner._state.closing or parent_id not in self._owner._state.runs:
                return False
            for key in _ancestor_ids(self._owner._state, parent_id):
                run = self._owner._run(key)
                if (
                    run.closing
                    or "cancel" in run.cutoff_kinds
                    or run.terminal is not None
                    or run.ending_request is not None
                    or run.cleanup_settled
                ):
                    return False
            return True

    def begin(self, parent_id: str, child_id: str) -> None:
        """Retain a parent until its original Outbox disposition is durable."""
        with self._owner._lock:
            parent = self._owner._state.runs.get(parent_id)
            if parent is None or self._owner._run(parent.root_id).closing:
                raise ControlDecisionUnavailable("Original root is closing.")
            parent.child_spawns.setdefault(child_id, None)

    def finish(self, parent_id: str, child_id: str) -> None:
        """Release only the original parent/child obligation, including unclaimed refusals."""
        with self._owner._lock:
            parent = self._owner._state.runs.get(parent_id)
            if parent is not None:
                parent.child_spawns.pop(child_id, None)
                if not parent.child_spawns:
                    parent.unresolved_spawn_writes.clear()

    def retain_write(self, parent_id: str, commit_id: str, original: object) -> None:
        """Retain only unresolved parent transactions that might leave no Outbox row."""
        with self._owner._lock:
            parent = self._owner._state.runs.get(parent_id)
            if parent is not None and parent.child_spawns:
                parent.unresolved_spawn_writes[commit_id] = original

    def pending(self, root_id: str | None) -> tuple[str, ...]:
        """Keep sealed parents addressable after handing off the root slot."""
        with self._owner._lock:
            state = self._owner._state
            if root_id is None:
                if not state.closing:
                    return ()
            else:
                root = state.runs.get(root_id)
                if not root or root.root_id != root_id or not (root.closing or root.cutoff_kinds):
                    return ()
            return tuple(key for key in _member_ids(state, root_id) if state.runs[key].child_spawns)

    def reserve_check(self, parent_id: str) -> bool:
        """Allow a single queued or running reconciliation on the parent's writer."""
        with self._owner._lock:
            # The writer ahead of this check may still be resolving its first receipt.
            if parent_id in self._checking:
                return False
            self._checking.add(parent_id)
            return True

    def originals(self, parent_id: str) -> tuple[object, ...]:
        with self._owner._lock:
            parent = self._owner._state.runs.get(parent_id)
            return tuple(parent.unresolved_spawn_writes.values()) if parent else ()

    def finish_check(self, parent_id: str) -> None:
        with self._owner._lock:
            self._checking.discard(parent_id)

    def reconcile(self, parent_id: str, remaining: frozenset[str]) -> None:
        """Consume verified original outcomes on the original parent writer."""
        with self._owner._lock:
            parent = self._owner._state.runs.get(parent_id)
            if parent is None:
                return
            parent.unresolved_spawn_writes.clear()
            for key in parent.child_spawns.keys() - remaining:
                if parent.child_spawns[key] is None:
                    del parent.child_spawns[key]

    def begin_registration(self, parent_id: str, child_id: str, original: object) -> bool:
        """Order a child writer against cutoff and retain its opaque request through actual I/O."""
        with self._owner._lock:
            if not self.registration_open(parent_id):
                return False
            pending = self._owner._run(parent_id).child_spawns
            if pending.get(child_id) is not None:
                raise RuntimeError("An unresolved child registration cannot be replaced.")
            pending[child_id] = original
            return True

    def pending_registration(self, parent_id: str, child_id: str) -> object | None:
        """Return only the original submission still awaiting a definitive outcome."""
        with self._owner._lock:
            parent = self._owner._state.runs.get(parent_id)
            return parent.child_spawns.get(child_id) if parent is not None else None

    def finish_registration(self, parent_id: str, child_id: str, original: object) -> None:
        """Release the exact writer after rollback or adoption of its stored child."""
        with self._owner._lock:
            pending = self._owner._run(parent_id).child_spawns
            if pending.get(child_id) is original:
                pending[child_id] = None
