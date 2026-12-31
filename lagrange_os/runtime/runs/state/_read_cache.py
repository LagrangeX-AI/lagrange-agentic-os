"""Bounded immutable-value and progression-scoped read caches for RunStateQueries."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock, local
from types import MappingProxyType
from typing import Generic, TypeVar

from lagrange_os.harness.session.facts import (
    RunFactChanges,
    RunFactSlice,
    RunReadSet,
    replace_fact_slice_control,
)
from lagrange_os.harness.session.planning import responsibility_identity
from lagrange_os.harness.session.state_port import RunMutationResult
from lagrange_os.runtime.control import ControlSnapshot

_T = TypeVar("_T")

ControlCacheKey = tuple[int, bool, bool, bool, bool, bool, bool]


def control_cache_key(
    snapshot: ControlSnapshot | None, *, diagnostic_execution: bool = False
) -> ControlCacheKey | None:
    """Capture the local RuntimeControl state that affects live Run fact visibility."""
    if snapshot is None:
        return None
    return (
        snapshot.generation,
        snapshot.recovery_blocked,
        snapshot.blocked,
        snapshot.closing,
        snapshot.terminal is not None,
        snapshot.terminal_committed,
        diagnostic_execution,
    )


class ImmutableValueCache(Generic[_T]):
    """Thread-safe bounded LRU cache for confirmed immutable values; never caches None."""

    def __init__(self, *, maxsize: int = 2048) -> None:
        if maxsize < 1:
            raise ValueError("Cache maxsize must be positive.")
        self._maxsize = maxsize
        self._lock = Lock()
        self._items: OrderedDict[str, _T] = OrderedDict()

    def get(self, key: str) -> _T | None:
        """Return a cached immutable value and refresh its recency."""
        with self._lock:
            value = self._items.get(key)
            if value is not None:
                self._items.move_to_end(key)
            return value

    def put(self, key: str, value: _T) -> None:
        """Store one confirmed immutable value, evicting the oldest entry at capacity."""
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            if len(self._items) > self._maxsize:
                self._items.popitem(last=False)


def facts_cover_reads(facts: RunFactSlice, reads: RunReadSet) -> bool:
    """Check whether one detached fact slice already contains every requested key."""
    if reads.include_latest_group and (
        facts.latest_group_id is not None and facts.latest_group_id not in facts.groups
    ):
        return False
    return (
        all(key in facts.operations for key in reads.operation_ids)
        and all(key in facts.groups for key in reads.group_ids)
        and all(
            key in facts.groups and key in facts.group_operation_ids
            for key in reads.related_group_ids
        )
        and all(key in facts.proposals for key in reads.proposal_ids)
        and all(
            rev in facts.proposal_counts and rev in facts.latest_proposals
            for rev in reads.proposal_revisions
        )
        and all(key in facts.responsibility_counts for key in reads.responsibility_ids)
    )


def missing_reads(facts: RunFactSlice, reads: RunReadSet) -> RunReadSet:
    """Select only the keys from ``reads`` that are absent from ``facts``."""
    return RunReadSet(
        operation_ids=tuple(key for key in reads.operation_ids if key not in facts.operations),
        group_ids=tuple(key for key in reads.group_ids if key not in facts.groups),
        proposal_ids=tuple(key for key in reads.proposal_ids if key not in facts.proposals),
        related_group_ids=tuple(
            key
            for key in reads.related_group_ids
            if key not in facts.groups or key not in facts.group_operation_ids
        ),
        include_latest_group=bool(
            reads.include_latest_group
            and facts.latest_group_id is not None
            and facts.latest_group_id not in facts.groups
        ),
        proposal_revisions=tuple(
            rev
            for rev in reads.proposal_revisions
            if rev not in facts.proposal_counts or rev not in facts.latest_proposals
        ),
        responsibility_ids=tuple(
            key for key in reads.responsibility_ids if key not in facts.responsibility_counts
        ),
    )


_MAPPING_FIELDS = frozenset(
    {
        "operations",
        "groups",
        "proposals",
        "group_operation_ids",
        "responsibility_counts",
        "proposal_counts",
        "latest_proposals",
    }
)


def _clone_slice(base: RunFactSlice, **updates: object) -> RunFactSlice:
    cloned = object.__new__(RunFactSlice)
    for name in (
        "header",
        "result",
        "revision",
        "control",
        "operations",
        "groups",
        "proposals",
        "latest_group_id",
        "group_operation_ids",
        "responsibility_counts",
        "proposal_counts",
        "latest_proposals",
    ):
        value = updates[name] if name in updates else getattr(base, name)
        if name in _MAPPING_FIELDS and isinstance(value, dict):
            value = MappingProxyType(value)
        object.__setattr__(cloned, name, value)
    return cloned


def merge_fact_slices(base: RunFactSlice, extra: RunFactSlice) -> RunFactSlice:
    """Combine two detached fact slices proven to belong to the exact same revision."""
    if base.revision != extra.revision or base.header.run_id != extra.header.run_id:
        raise ValueError("Cannot merge fact slices from different Run revisions.")
    return _clone_slice(
        extra,
        operations={**base.operations, **extra.operations},
        groups={**base.groups, **extra.groups},
        proposals={**base.proposals, **extra.proposals},
        group_operation_ids={**base.group_operation_ids, **extra.group_operation_ids},
        responsibility_counts={**base.responsibility_counts, **extra.responsibility_counts},
        proposal_counts={**base.proposal_counts, **extra.proposal_counts},
        latest_proposals={**base.latest_proposals, **extra.latest_proposals},
    )


def _updated_group_operations(
    before: RunFactSlice, delta: RunFactChanges, new_group_ids: tuple[str, ...]
) -> dict[str, tuple[str, ...]]:
    members = dict(before.group_operation_ids)
    for group_id in new_group_ids:
        members.setdefault(group_id, ())
    for record in delta.operations:
        op_group_id = record.ref.decision_group_id
        if op_group_id is not None and op_group_id in members:
            current = members[op_group_id]
            if record.ref.operation_id not in current:
                members[op_group_id] = (*current, record.ref.operation_id)
    return members


def _updated_responsibilities(
    before: RunFactSlice, mutation: RunMutationResult
) -> dict[tuple[str | int, ...], int]:
    counts = dict(before.responsibility_counts)
    for old_record, new_record in mutation.operation_changes:
        old_id = responsibility_identity(old_record) if old_record is not None else None
        new_id = responsibility_identity(new_record)
        if old_id == new_id:
            continue
        if old_id is not None and old_id in counts:
            counts[old_id] -= 1
        if new_id is not None and new_id in counts:
            counts[new_id] += 1
    return counts


def _updated_proposal_indexes(
    before: RunFactSlice, mutation: RunMutationResult
) -> tuple[dict[int, int], dict[int, object]]:
    counts = dict(before.proposal_counts)
    latest: dict[int, object] = dict(before.latest_proposals)
    for old_proposal, new_proposal in mutation.proposal_changes:
        rev = new_proposal.input_revision
        if rev not in counts:
            continue
        if old_proposal is None:
            counts[rev] += 1
            latest[rev] = new_proposal
        else:
            current = latest.get(rev)
            if current is not None and getattr(current, "iteration_id", None) == (
                new_proposal.iteration_id
            ):
                latest[rev] = new_proposal
    return counts, latest


def project_fact_slice(
    before: RunFactSlice,
    delta: RunFactChanges,
    mutation: RunMutationResult,
) -> RunFactSlice:
    """Derive the exact post-commit RunFactSlice after storage confirms a commit."""
    if not mutation.changed:
        return replace_fact_slice_control(before, mutation.after)
    new_groups = tuple(
        group.group_id for group in delta.groups if before.groups.get(group.group_id) is None
    )
    proposal_counts, latest_proposals = _updated_proposal_indexes(before, mutation)
    next_header = delta.header or before.header
    if next_header.planning_input_revision > before.header.planning_input_revision:
        next_rev = next_header.planning_input_revision
        if next_rev not in proposal_counts and not any(
            prop.input_revision == next_rev for prop in delta.proposals
        ):
            proposal_counts[next_rev] = 0
            latest_proposals[next_rev] = None
    return _clone_slice(
        before,
        header=next_header,
        result=delta.result if delta.result_changed else before.result,
        revision=mutation.after_revision,
        control=mutation.after,
        operations={**before.operations, **{op.ref.operation_id: op for op in delta.operations}},
        groups={**before.groups, **{group.group_id: group for group in delta.groups}},
        proposals={**before.proposals, **{prop.iteration_id: prop for prop in delta.proposals}},
        latest_group_id=new_groups[-1] if new_groups else before.latest_group_id,
        group_operation_ids=_updated_group_operations(before, delta, new_groups),
        responsibility_counts=_updated_responsibilities(before, mutation),
        proposal_counts=proposal_counts,
        latest_proposals=latest_proposals,
    )


@dataclass(frozen=True)
class CachedRunFacts:
    """One thread-local fact slice valid only while lane stamp and local control match."""

    facts: RunFactSlice
    lane_stamp: int
    control_key: ControlCacheKey


class ProgressionReadCache:
    """Thread-local read cache scoped strictly to active Run progression turns."""

    def __init__(self) -> None:
        self._state = local()

    def _active_scopes(self) -> dict[str, CachedRunFacts] | None:
        return getattr(self._state, "entries", None)

    def _allowed_runs(self) -> set[str] | None:
        return getattr(self._state, "runs", None)

    @contextmanager
    def scope(self, run_id: str) -> Iterator[None]:
        """Enable progression-scoped caching for ``run_id`` on the current thread."""
        entries: dict[str, CachedRunFacts] | None = getattr(self._state, "entries", None)
        runs: set[str] | None = getattr(self._state, "runs", None)
        created = entries is None
        added_run = False
        if created:
            entries = {}
            runs = {run_id}
            self._state.entries = entries
            self._state.runs = runs
        else:
            assert runs is not None
            if run_id not in runs:
                runs.add(run_id)
                added_run = True
        try:
            yield
        finally:
            if created:
                self._state.entries = None
                self._state.runs = None
            elif added_run and runs is not None and entries is not None:
                runs.discard(run_id)
                entries.pop(run_id, None)

    def active_for(self, run_id: str) -> bool:
        """Report whether the current thread holds an active progression scope for ``run_id``."""
        runs = self._allowed_runs()
        return runs is not None and run_id in runs

    def get(
        self, run_id: str, lane_stamp: int, control_key: ControlCacheKey | None
    ) -> RunFactSlice | None:
        """Return a cached slice if and only if stamp and control state still match."""
        entries = self._active_scopes()
        if entries is None or control_key is None:
            return None
        entry = entries.get(run_id)
        if entry is None:
            return None
        if entry.lane_stamp != lane_stamp or entry.control_key != control_key:
            entries.pop(run_id, None)
            return None
        return entry.facts

    def put(
        self,
        run_id: str,
        facts: RunFactSlice,
        lane_stamp: int,
        control_key: ControlCacheKey | None,
    ) -> None:
        """Store or merge a confirmed slice into the current thread's progression scope."""
        entries = self._active_scopes()
        runs = self._allowed_runs()
        if entries is None or runs is None or run_id not in runs or control_key is None:
            return
        existing = entries.get(run_id)
        if existing is not None and existing.facts.revision == facts.revision:
            facts = merge_fact_slices(existing.facts, facts)
        entries[run_id] = CachedRunFacts(facts, lane_stamp, control_key)

    def invalidate(self, run_id: str) -> None:
        """Drop any cached slice for ``run_id`` on the current thread."""
        entries = self._active_scopes()
        if entries is not None:
            entries.pop(run_id, None)


def with_has_recovery(
    facts: RunFactSlice, has_recovery: bool, *, diagnostic_execution: bool = False
) -> RunFactSlice:
    """Overlay local recovery containment and diagnostic admission onto one detached fact slice."""
    if (
        facts.control.has_recovery == has_recovery
        and facts.control.diagnostic_execution == diagnostic_execution
    ):
        return facts
    return replace_fact_slice_control(
        facts,
        replace(
            facts.control,
            has_recovery=has_recovery,
            diagnostic_execution=diagnostic_execution,
        ),
    )
