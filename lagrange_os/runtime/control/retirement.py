"""Retire whole terminal trees only after exact canonical proof and actual owner exit."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from threading import Timer
from typing import TYPE_CHECKING

from lagrange_os.runtime.control._state import (
    AcceptanceTicket,
    InvocationReference,
    ProgressionTicket,
    _identity,
    _member_ids,
    _same_members,
    _unflushed_local_guards,
    _validate_scope_evidence,
    publish_control_wakes,
)

if TYPE_CHECKING:
    from lagrange_os.runtime.control.controller import RuntimeControl
    from lagrange_os.runtime.control.incoming import AnomalyMetadata


@dataclass(frozen=True)
class SubtreeCandidate:
    """Live lineage sampled together before the independent canonical proof."""

    root_run_id: str
    parent_run_id: str
    recovery_generation: int
    members: tuple[str, ...]


@dataclass(frozen=True)
class ForceReleasePreparation:
    """Detached execution metadata collected before Run resource abandonment and slot release."""

    root_run_id: str | None
    member_ids: tuple[str, ...]
    released_device_ids: tuple[str, ...]
    detached_progressions: tuple[ProgressionTicket, ...]
    detached_verifications: tuple[InvocationReference, ...]


class RetirementControl:
    """Consume verified finite tree evidence under the original Control lock."""

    def __init__(self, owner: RuntimeControl) -> None:
        self._owner = owner

    def candidates(self, run_id: str) -> tuple[str, ...]:
        """Capture only this live root tree, without enumerating stored history."""
        with self._owner._lock:
            state = self._owner._state
            run = state.runs.get(run_id)
            if run is None:
                return ()
            members = _member_ids(state, run.root_id)
            if not self._owners_exited(members):
                return ()
            return tuple(sorted(members))

    def subtree_candidates(self, run_id: str) -> SubtreeCandidate | None:
        """Capture a settled non-root subtree while its parent remains live."""
        with self._owner._lock:
            state = self._owner._state
            run = state.runs.get(run_id)
            if run is None or run.parent_id is None:
                return None
            members = _member_ids(state, run_id)
            if not self._subtree_exited(run.root_id, members):
                return None
            return SubtreeCandidate(
                run.root_id,
                run.parent_id,
                state.runs[run.root_id].recovery_generation,
                tuple(sorted(members)),
            )

    def _subtree_exited(self, root_id: str, members: frozenset[str]) -> bool:
        state = self._owner._state
        return (
            "recovery" not in state.runs[root_id].cutoff_kinds
            and self._owners_exited(members, include_capacity_handoffs=False)
            and all(state.runs[key].cleanup_settled for key in members)
            and not any(meta.run_id in members for meta in self._owner._anomalies.values())
            and not any(item[0] in members for item in self._owner._contained_executions)
            and not any(call.request.operation_id in members for call in state.invocations.values())
            and not self._has_subtree_devices(members)
            and not self._has_subtree_hooks(root_id, members)
        )

    def _has_subtree_devices(self, members: frozenset[str]) -> bool:
        return any(
            device.run_id in members
            or device.branch_run_id in members
            or (device.fenced_operation is not None and device.fenced_operation[0] in members)
            for device in self._owner._state.devices.values()
        )

    def _has_subtree_hooks(self, root_id: str, members: frozenset[str]) -> bool:
        hooks = self._owner.hooks
        if hooks is None:
            return False
        if any(run_id in members for run_id, _ in hooks.start_refs):
            return True
        tree = hooks.trees.get(root_id)
        if tree is None:
            return False
        return bool(
            not members.isdisjoint(tree.run_ids)
            or not members.isdisjoint(tree.checkpoints)
            or not members.isdisjoint(tree.waiting_parents)
            or not members.isdisjoint(tree.clock.deadlines)
            or not members.isdisjoint(tree.clock.observed)
            or any(op_run_id in members for op_run_id, _ in tree.active_operations)
        )

    def claim(
        self,
        run_id: str,
        revisions: tuple[tuple[str, int], ...],
        *,
        query_resource_id: str | None = None,
        subtree: SubtreeCandidate | None = None,
    ) -> tuple[tuple[str, ...], tuple[Callable[[], None], ...], tuple[Timer, ...]]:
        """Release the tree atomically, returning external notifications to the caller."""
        _validate_scope_evidence(revisions)
        with self._owner._lock:
            state = self._owner._state
            run = state.runs.get(run_id)
            if run is None or subtree and run.parent_id is None:
                return (), (), ()
            members = _member_ids(state, run_id if subtree else run.root_id)
            root = state.runs.get(subtree.root_run_id) if subtree is not None else None
            if subtree is not None and (
                run.parent_id != subtree.parent_run_id
                or run.root_id != subtree.root_run_id
                or root is None
                or root.recovery_generation != subtree.recovery_generation
                or not self._subtree_exited(run.root_id, members)
            ):
                return (), (), ()
            if not _same_members(members, revisions):
                return (), (), ()
            hooks = self._owner.hooks
            tree = hooks.trees.get(run.root_id) if hooks is not None else None
            if not subtree and tree is not None and tree.clock.pending is not None:
                return (), (), ()
            if not self._owners_exited(members, include_capacity_handoffs=subtree is None):
                return (), (), ()
            users = tuple(use for use in state.resource_uses.values() if use.run_id in members)
            if users:
                if query_resource_id is not None and all(
                    use.purpose == "query" and use.resource_ids == (query_resource_id,)
                    for use in users
                ):
                    state.runs[run_id if subtree else run.root_id].query_exit_waiting = True
                return (), (), ()
            callbacks = self._discard(members)
            retired_tree = (
                hooks.trees.pop(run.root_id, None) if hooks is not None and not subtree else None
            )
            timers = hooks.take_tree_timers_locked(retired_tree) if hooks and retired_tree else ()
        return tuple(sorted(members)), callbacks, timers

    def _owners_exited(
        self, members: frozenset[str], *, include_capacity_handoffs: bool = True
    ) -> bool:
        state = self._owner._state
        return (
            all(
                state.runs[key].terminal_committed
                and not state.runs[key].child_spawns
                and not state.runs[key].progression_dirty
                for key in members
            )
            and not any(item.run_id in members for item in state.notifications.values())
            and self.execution_exited(members, include_capacity_handoffs=include_capacity_handoffs)
        )

    def execution_exited(
        self, members: frozenset[str], *, include_capacity_handoffs: bool = False
    ) -> bool:
        """Under Control, distinguish irrevocable cutoff from final record retirement."""
        state = self._owner._state
        return not (
            any(
                (
                    not state.runs[key].terminal_committed
                    and state.runs[key].ending_status not in {"failed", "cancelled"}
                    and not (
                        state.runs[key].closing
                        and self._owner.abandoned.terminal_write_expired(key)
                    )
                )
                or state.runs[key].progression is not None
                or state.runs[key].progression_thread_id is not None
                for key in members
            )
            or any(item.ticket.run_id in members for item in state.invocations.values())
            or any(item.ticket.run_id in members for item in state.dispatches.values())
            or any(item.run_id in members for item in state.constructions.values())
            or any(item.invocation.ticket.run_id in members for item in state.controls.values())
            or _unflushed_local_guards(state, members) > 0
            or any(
                item.run_id in members
                and (
                    not item.closed
                    or item.users
                    or item.close_ticket is not None
                    or item.close_thread_id is not None
                )
                for item in state.resources.values()
            )
            or any(
                item.run_id in members or item.branch_run_id in members
                for item in state.devices.values()
            )
            or self._owner.work.has_scope_work(
                members,
                include_delivery=False,
                include_capacity_handoffs=include_capacity_handoffs,
            )
        )

    def _discard(self, members: frozenset[str]) -> tuple[Callable[[], None], ...]:
        state = self._owner._state
        for key in members:
            run = state.runs.pop(key)
            self._owner.work._retire_recovery_locked(key)
            if run.parent_id is not None and run.parent_id not in members:
                siblings = state.children.get(run.parent_id)
                if siblings is not None:
                    siblings.pop(key, None)
                    if not siblings:
                        del state.children[run.parent_id]
            state.children.pop(key, None)
            state.terminal_input_waiters.pop(key, None)
            if run.terminal is not None:
                self._owner.abandoned._forget_terminal_write_locked(run.terminal)
            self._owner._ingress_backpressure.discard(key)
        callbacks = self._owner._release_root_slot_locked() if state.root_slot in members else ()
        for key, item in tuple(state.finished_constructions.items()):
            if item.run_id in members:
                del state.finished_constructions[key]
                state.construction_results.pop(item.token, None)
        for resource_id, resource in tuple(state.resources.items()):
            if resource.run_id in members:
                del state.resources[resource_id]
        for budget_key in tuple(self._owner._budgets):
            if budget_key[0] in members:
                del self._owner._budgets[budget_key]
        for evidence_key in tuple(self._owner._operation_evidence):
            if evidence_key[0] in members:
                del self._owner._operation_evidence[evidence_key]
        for execution in tuple(self._owner._contained_executions):
            if execution[0] in members:
                del self._owner._contained_executions[execution]
        return callbacks

    def anomalies(self) -> tuple[tuple[str, AnomalyMetadata], ...]:
        """Read the bounded active ingress identities for canonical closed-proof checks."""
        with self._owner._lock:
            return tuple(self._owner._anomalies.items())

    def release_anomaly(self, anomaly_id: str, original: AnomalyMetadata) -> bool:
        """Forget this exact local fence after the owner has read a canonical closed source."""
        with self._owner._lock:
            if self._owner._anomalies.get(anomaly_id) != original:
                return False
            del self._owner._anomalies[anomaly_id]
            return True

    def prepare_force_release_root_slot(
        self,
        *,
        reason: str,
        expected_root_run_id: str | None = None,
        expected_execution_generation: int | None = None,
    ) -> ForceReleasePreparation:
        """Seal the occupied root tree and detach its active execution and device leases."""
        _identity(reason)
        terminal_wakes: tuple[tuple[str, Callable[[str], None]], ...] = ()
        with ExitStack() as release_workers:
            with self._owner._lock:
                state = self._owner._state
                if state.closing and expected_root_run_id is None:
                    raise RuntimeError("Runtime admission is sealed.")
                root_id = state.root_slot
                if expected_root_run_id is not None:
                    _identity(expected_root_run_id)
                if expected_execution_generation is not None:
                    if (
                        expected_root_run_id is None
                        or type(expected_execution_generation) is not int
                        or expected_execution_generation < 1
                    ):
                        raise ValueError(
                            "An execution generation requires a specific original root."
                        )
                    if (
                        state.root_start is None
                        or state.root_start[2] != expected_execution_generation
                    ):
                        return ForceReleasePreparation(None, (), (), (), ())
                if root_id is None or (
                    expected_root_run_id is not None and root_id != expected_root_run_id
                ):
                    return ForceReleasePreparation(None, (), (), (), ())
                members = _member_ids(state, root_id) if root_id in state.runs else frozenset()
                if members:
                    self._owner.cutoff(
                        root_id,
                        kind="close",
                        reason=f"operator_force_release: {reason}",
                        event_id=f"operator-force-release:{root_id}",
                    )
                    released_devices = self._owner.devices._force_release_members_locked(members)
                else:
                    released_devices = ()
                    if state.root_start and state.root_start[0] is not None:
                        key, digest, generation = state.root_start
                        assert key is not None
                        state.revoked_starts[key] = digest, generation, root_id
                    state.reserved_root_cutoffs[root_id] = f"operator_force_release: {reason}"
                # Leave in-flight registrations with their original writers.
                if not members or any(state.runs[key].child_spawns for key in members):
                    self._record_force_release(root_id, reason)
                    release_workers.callback(
                        publish_control_wakes, self._owner._release_root_slot_locked()
                    )
                    return ForceReleasePreparation(root_id, (), released_devices, (), ())
                for member in members:
                    state.runs[member].force_releasing = True
                progressions, verifications = self._detach_member_executions_locked(
                    members, release_workers
                )
                terminal_wakes = self._owner.calls._take_terminal_wakes()
                self._owner._input_changed.notify_all()
        for wake_run_id, notify in terminal_wakes:
            notify(wake_run_id)
        return ForceReleasePreparation(
            root_id,
            tuple(sorted(members)),
            released_devices,
            progressions,
            verifications,
        )

    def complete_force_release_root_slot(
        self, root_run_id: str, member_ids: tuple[str, ...], *, reason: str
    ) -> tuple[str, ...]:
        """Discard the detached root tree, release root_slot and wake slot observers."""
        _identity(root_run_id)
        _identity(reason)
        if not member_ids:
            return ()
        with self._owner._lock:
            unclosed = self._unclosed_member_resource_ids_locked(root_run_id, member_ids)
        for resource_id in unclosed:
            self._owner.abandoned.detach_resource(resource_id, None)
        with self._owner._lock:
            detached, callbacks, timers = self._finalize_force_release_locked(
                root_run_id, member_ids, reason
            )
        publish_control_wakes(callbacks)
        for timer in timers:
            timer.cancel()
        self._owner.abandoned.close_released_resources()
        return detached

    def _finalize_force_release_locked(
        self, root_run_id: str, member_ids: tuple[str, ...], reason: str
    ) -> tuple[tuple[str, ...], tuple[Callable[[], None], ...], tuple[Timer, ...]]:
        state = self._owner._state
        present = self._present_members_locked(root_run_id, member_ids)
        if not present and state.root_slot != root_run_id:
            return (), (), ()
        hooks = self._owner.hooks
        retired_tree = hooks.trees.pop(root_run_id, None) if hooks is not None else None
        timers = hooks.take_tree_timers_locked(retired_tree) if hooks and retired_tree else ()
        detached: tuple[str, ...] = ()
        callbacks: tuple[Callable[[], None], ...] = ()
        if present:
            detached = tuple(sorted(present))
            callbacks = (
                *self._discard(present),
                *self._owner._pop_activation_observers_locked(present),
            )
        elif state.root_slot == root_run_id:
            callbacks = self._owner._release_root_slot_locked()
        self._record_force_release(root_run_id, reason)
        self._owner._input_changed.notify_all()
        return detached, callbacks, timers

    def _record_force_release(self, root_run_id: str, reason: str) -> None:
        self._owner.abandoned.degraded(
            self._owner.runtime_id, "operator_force_release_root_slot", root_run_id, reason
        )

    def _present_members_locked(
        self, root_run_id: str, member_ids: tuple[str, ...]
    ) -> frozenset[str]:
        state = self._owner._state
        present = frozenset(key for key in member_ids if key in state.runs)
        if root_run_id in state.runs:
            present |= _member_ids(state, root_run_id)
        return present

    def _unclosed_member_resource_ids_locked(
        self, root_run_id: str, member_ids: tuple[str, ...]
    ) -> tuple[str, ...]:
        present = self._present_members_locked(root_run_id, member_ids)
        if not present:
            return ()
        return tuple(
            resource_id
            for resource_id, resource in self._owner._state.resources.items()
            if resource.run_id in present and not resource.closed
        )

    def _detach_member_executions_locked(
        self, members: frozenset[str], release_workers: ExitStack
    ) -> tuple[tuple[ProgressionTicket, ...], tuple[InvocationReference, ...]]:
        progressions = self._detach_member_progressions_locked(members)
        verifications = self._detach_member_invocations_locked(members, release_workers)
        self._clear_member_queues_locked(members)
        return progressions, verifications

    def _detach_member_progressions_locked(
        self, members: frozenset[str]
    ) -> tuple[ProgressionTicket, ...]:
        state = self._owner._state
        progressions: list[ProgressionTicket] = []
        for key in members:
            run = state.runs[key]
            if run.progression is not None:
                progressions.append(run.progression)
                run.progression = None
                run.progression_thread_id = None
                run.progression_started = False
                run.progression_dirty = False
        return tuple(progressions)

    def _detach_member_invocations_locked(
        self, members: frozenset[str], release_workers: ExitStack
    ) -> tuple[InvocationReference, ...]:
        state = self._owner._state
        verifications: list[InvocationReference] = []
        for call in tuple(state.invocations.values()):
            if call.ticket.run_id not in members:
                continue
            if call.request.kind == "verification":
                verifications.append(self._owner.calls._reference(call))
            if call.acceptance is not None and call.acceptance.active:
                self._clear_acceptance_locked(call.acceptance)
            self._owner.abandoned.detach_invocation(call.ticket, release_workers)
        return tuple(verifications)

    def _clear_member_queues_locked(self, members: frozenset[str]) -> None:
        state = self._owner._state
        for dispatch_token, dispatch in tuple(state.dispatches.items()):
            if dispatch.ticket.run_id in members:
                del state.dispatches[dispatch_token]
        for token, notification in tuple(state.notifications.items()):
            if notification.run_id in members:
                del state.notifications[token]
        for use in tuple(state.resource_uses.values()):
            if use.run_id in members:
                self._owner.abandoned.detach_use(use)

    def _clear_acceptance_locked(self, ticket: AcceptanceTicket) -> None:
        state = self._owner._state
        if ticket.owner != self._owner._nonce or not ticket.active:
            return
        scope = state if ticket.run_id is None else state.runs.get(ticket.run_id)
        if scope is not None:
            scope.unflushed_local_guards = max(0, scope.unflushed_local_guards - 1)
        ticket.use.active = False
