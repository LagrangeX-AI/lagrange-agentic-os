"""Short local permission operations, independent of storage and execution I/O."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from threading import Condition, RLock, get_ident
from typing import Literal, TypeVar
from uuid import uuid4

from lagrange_os.common.time import normalize_iso, now_iso
from lagrange_os.runtime.control._calls import InvocationControl
from lagrange_os.runtime.control._devices import DeviceControl
from lagrange_os.runtime.control._incoming import IncomingControl
from lagrange_os.runtime.control._resources import ResourceControl
from lagrange_os.runtime.control._spawns import ChildSpawnControl
from lagrange_os.runtime.control._state import (
    AcceptanceTicket,
    CommitOutcome,
    ControlSnapshot,
    CutoffKind,
    CutoffResult,
    DeadlineExpiry,
    NotificationTicket,
    ProgressionTicket,
    ResourceUseTicket,
    TerminalStatus,
    TerminalTicket,
    _ancestor_ids,
    _control_snapshot,
    _device_lease,
    _diagnostic_action,
    _diagnostic_scope,
    _execution_blocked,
    _has_responsibilities,
    _has_responsibilities_in_scope,
    _identity,
    _is_descendant,
    _member_ids,
    _revision,
    _Run,
    _same_members,
    _scope_blocked,
    _State,
    _unflushed_local_guards,
    _validate_commit_outcome,
    _validate_scope_evidence,
    publish_control_wakes,
)
from lagrange_os.runtime.control.abandoned import AbandonedControl
from lagrange_os.runtime.control.hook_state import HookState
from lagrange_os.runtime.control.incoming import (
    AnomalyMetadata,
    BudgetPurpose,
    ControlBudget,
    OperationEvidence,
)
from lagrange_os.runtime.control.retirement import RetirementControl
from lagrange_os.runtime.control.run_writes import RunWriteQueue
from lagrange_os.runtime.control.work import WorkRegistry

_T = TypeVar("_T")
_K = TypeVar("_K")


class RuntimeControl:
    """Own one Runtime's local permissions and original process responsibilities.

    Permission changes are metadata operations under one private lock. Original
    input waits release that same lock. Supplied handles, storage, executors and
    progress callbacks stay outside its critical section.
    Callers validate domain evidence outside control; committed revisions are
    storage evidence, input revisions are progression inputs, and generation
    and dispatch_epoch describe local authority, not source event ordering.
    """

    def __init__(
        self,
        runtime_id: str,
        *,
        invocation_limit: int = 32,
        control_limit: int = 4,
        acceptance_limit: int = 128,
    ) -> None:
        _identity(runtime_id)
        for limit in (invocation_limit, control_limit, acceptance_limit):
            if type(limit) is not int or limit < 1:
                raise ValueError("Control capacities must be positive integers.")
        self.runtime_id = runtime_id
        self._invocation_limit = invocation_limit
        self._control_limit = control_limit
        self._acceptance_limit = acceptance_limit
        self._nonce = uuid4().int
        self._lock = RLock()
        self._input_changed = Condition(self._lock)
        self._state = _State()
        self.abandoned = AbandonedControl(self)
        self.hooks: HookState | None = None
        self._root_observers: dict[object, Callable[[], None]] = {}
        self._activation_observers: dict[str, dict[object, Callable[[], None]]] = {}
        self.calls = InvocationControl(self)
        self.resources = ResourceControl(self)
        self.devices = DeviceControl(self)
        self.incoming = IncomingControl(self)
        self.work = WorkRegistry(self._lock, capacity=acceptance_limit)
        self.retirement = RetirementControl(self)
        self.spawns = ChildSpawnControl(self)
        self._anomalies: dict[str, AnomalyMetadata] = {}
        self._ingress_backpressure: set[str | None] = set()
        self._budgets: dict[tuple[str, BudgetPurpose], ControlBudget] = {}
        self._operation_evidence: dict[tuple[str, str], OperationEvidence] = {}
        self._contained_executions: dict[tuple[str, str, int | None], int] = {}
        self._close_progress: object | None = None

    def new_run_writer(self, on_idle: Callable[[str | None], None] | None = None) -> RunWriteQueue:
        """Create local write admission whose idle proof shares the Control critical section."""
        return RunWriteQueue(
            control_lock=self._lock,
            on_idle=on_idle,
            has_live_scope=lambda run_id: run_id in self._state.runs,
        )

    def publish_close_progress(self, progress: object) -> None:
        """Publish one immutable local cleanup projection without transferring any
        responsibility.
        """
        with self._lock:
            self._close_progress = progress

    def close_progress(self) -> object | None:
        """Read the last completed projection while an actual cleanup worker may still be
        blocked.
        """
        with self._lock:
            return self._close_progress

    @property
    def is_closing(self) -> bool:
        """Read the Runtime-wide admission cutoff without exposing its lock or mutable flag."""
        with self._lock:
            return self._state.closing

    @property
    def close_scope(self) -> Literal["local", "scene"]:
        """Resource retirement alone cannot choose scene cleanup."""
        with self._lock:
            return self._state.close_scope or "local"

    def register_run(
        self,
        run_id: str,
        parent_run_id: str | None = None,
        *,
        stored: bool = False,
        execution_admitted: bool = True,
    ) -> None:
        """Adopt confirmed lineage before taking any execution responsibility."""
        _identity(run_id)
        with self._lock:
            previous = self._state.runs.get(run_id)
            if previous is not None:
                if previous.parent_id != parent_run_id:
                    raise ValueError("Run ancestry cannot change.")
                return
            if not stored and (
                self._state.blocked
                or self._state.closing
                or parent_run_id is not None
                and _scope_blocked(self._state, parent_run_id)
            ):
                raise RuntimeError("Runtime or parent admission is sealed.")
            root_id = self._run(parent_run_id).root_id if parent_run_id is not None else run_id
            self._state.runs[run_id] = _Run(
                parent_run_id, root_id, execution_admitted=execution_admitted
            )
            if parent_run_id is not None:
                self._state.children.setdefault(parent_run_id, {})[run_id] = None
            if stored and self.hooks is not None:
                self.hooks.reserve(run_id, root_id)
            if parent_run_id is None:
                self._input_changed.notify_all()
            if run_id in self._state.reserved_root_cutoffs:
                self.cutoff(run_id, kind="close", reason=self._state.reserved_root_cutoffs[run_id])

    def execution_permitted(self, run_id: str) -> bool:
        """Read ordinary or explicitly restricted diagnostic progression authority."""
        with self._lock:
            return not _execution_blocked(self._state, run_id)

    def planning_scope_state(self, run_id: str) -> tuple[str, int, bool]:
        """Atomically snapshot root identity, generation and progression permission."""
        with self._lock:
            run = self._run(run_id)
            root_id = run.root_id
            generation = self._run(root_id).generation
            permitted = not _execution_blocked(self._state, run_id)
            return root_id, generation, permitted

    def is_diagnostic_run(self, run_id: str) -> bool:
        """Read the immutable diagnostic role, including after its generation expires."""
        with self._lock:
            return self._run(run_id).diagnostic_generation is not None

    def admit_diagnostic_run(self, run_id: str, root_run_id: str, generation: int) -> None:
        """Bind a canonically verified grant-free child to its original containment."""
        with self._lock:
            run = self._run(run_id)
            if (
                run.parent_id is None
                or run.root_id != root_run_id
                or self._generation(run_id) != generation
                or not _diagnostic_scope(self._state, run_id)
            ):
                raise ValueError("Diagnostic child scope is stale or conflicts.")
            if run.diagnostic_generation not in {None, generation}:
                raise ValueError("Diagnostic child generation cannot change.")
            run.diagnostic_generation = generation

    def authorize_diagnostic_action(
        self, run_id: str, action_id: str, *, root_run_id: str, generation: int
    ) -> None:
        """Reserve only a validated diagnostic Action, never ordinary root progression."""
        with self._lock:
            run = self._run(run_id)
            if (
                run.root_id != root_run_id
                or self._generation(run_id) != generation
                or not _diagnostic_scope(self._state, run_id)
            ):
                raise ValueError("Diagnostic Action scope is stale or conflicts.")
            run.diagnostic_actions[action_id] = generation

    def retain_rejected_diagnostic_request(
        self,
        run_id: str,
        *,
        root_run_id: str,
        requested_generation: int,
        original: object,
        reason: str,
    ) -> bool:
        """End a never-admitted child only while its original scope remains in recovery.

        The caller verifies its canonical delegation outside Control. Actual
        execution owners and previously admitted diagnostics keep their existing
        cleanup path; this never grants authority or retires parent obligations.
        """
        with self._lock:
            run = self._state.runs.get(run_id)
            if (
                run is None
                or run.parent_id is None
                or run.root_id != root_run_id
                or not 0 < requested_generation < self._generation(run_id)
                or run.execution_admitted
                or run.diagnostic_generation is not None
                or not _diagnostic_scope(self._state, run_id)
                or run.ending_request is not None
                or run.progression is not None
                or _unflushed_local_guards(self._state, _member_ids(self._state, run_id))
                or _has_responsibilities_in_scope(self._state, run_id, queries=False)
            ):
                return False
            return (
                self._commit_end_request_locked(
                    run_id, status="failed", original=original, reason=reason
                )
                is original
            )

    def diagnostic_action_permitted(self, run_id: str, action_id: str) -> bool:
        """Read this exact Action's live credential without unblocking the Run."""
        with self._lock:
            return _diagnostic_action(self._state, run_id, action_id)

    def retain_expired_diagnostic_request(
        self,
        run_id: str,
        *,
        root_run_id: str,
        admitted_generation: int,
        current_generation: int,
        original: object,
        reason: str,
    ) -> bool:
        """End only an expired diagnostic child with no actual execution users.

        The caller verifies canonical delegation and unresolved Operations before
        this atomic local recheck. No old permission is renewed or owner dropped.
        """
        with self._lock:
            run = self._state.runs.get(run_id)
            if (
                run is None
                or run.root_id != root_run_id
                or run.parent_id != root_run_id
                or run.diagnostic_generation != admitted_generation
                or admitted_generation >= current_generation
                or self._generation(run_id) != current_generation
                or not _diagnostic_scope(self._state, run_id)
                or run.ending_request is not None
                or run.progression is not None
                or _unflushed_local_guards(self._state, _member_ids(self._state, run_id))
                or _has_responsibilities_in_scope(self._state, run_id, queries=False)
            ):
                return False
            return (
                self._commit_end_request_locked(
                    run_id, status="failed", original=original, reason=reason
                )
                is original
            )

    def root_admission(self) -> tuple[str | None, bool]:
        """Read actual current occupancy and the local admission seal atomically."""
        with self._lock:
            return self._state.root_slot, self._state.blocked or self._state.closing

    def is_current_run(self, run_id: str) -> bool:
        """A retained cleanup owner cannot route faults into a successor tree."""
        with self._lock:
            state = self._state
            run = state.runs.get(run_id)
            if run is None:
                return False
            root = state.runs[run.root_id]
            if state.root_slot is not None:
                return state.root_slot == run.root_id and not root.force_releasing
            return not (root.closing or "cancel" in root.cutoff_kinds or root.terminal_committed)

    def revoke_start(
        self, key: str, digest: str, generation: int, reason: str
    ) -> tuple[str | None, bool, bool]:
        """Seal this Start and report its root, reservation and need for local cancellation."""
        with self._lock:
            state = self._state
            if state.closing:
                raise RuntimeError("Runtime admission is sealed.")
            owner = state.root_start
            matching = owner is not None and owner[0] == key
            previous = state.revoked_starts.get(key)
            if (matching and owner != (key, digest, generation)) or (
                previous and previous[:2] != (digest, generation)
            ):
                raise ValueError("Start revocation targets another execution.")
            if previous:
                original = previous[2]
                return None, original is not None and original in state.reserved_root_cutoffs, False
            state.revoked_starts[key] = digest, generation, state.root_slot if matching else None
            if not matching or state.root_slot is None:
                return None, False, False
            run_id = state.root_slot
            reserved = run_id not in state.runs
            cancel = False
            if reserved:
                state.reserved_root_cutoffs[run_id] = reason
            else:
                self.cutoff(run_id, kind="cancel", reason=reason)
                self.devices._force_release_members_locked(_member_ids(state, run_id))
                run = state.runs[run_id]
                cancel = run.terminal is None and run.ending_status in (None, "succeeded")
            callbacks = self._release_root_slot_locked()
        publish_control_wakes(callbacks)
        return run_id, reserved, cancel

    def reserve_root_slot(
        self,
        run_id: str,
        *,
        key: str | None = None,
        digest: str = "",
        generation: int = 1,
        timeout_s: float = 0,
    ) -> str | None:
        """Join only an identical registration. Cutoff and release wake the retry."""
        identity = key, digest, generation
        with self._input_changed:
            state = self._state
            owner = state.root_slot
            if owner is not None and key is not None and state.root_start == identity:
                if not self._input_changed.wait_for(
                    lambda: owner in state.runs or state.root_slot != owner or state.closing,
                    timeout_s,
                ):
                    raise TimeoutError("Original root registration is still pending.")
            if state.closing or state.blocked:
                raise RuntimeError("Runtime admission is sealed.")
            if key is not None and key in state.revoked_starts:
                raise RuntimeError("The original Start was revoked.")
            if state.root_slot is not None:
                return state.root_slot
            state.root_start = identity
            state.root_slot = run_id
            return None

    def release_root_reservation(self, run_id: str) -> None:
        """Release capacity after a definitively unsuccessful registration."""
        with self._lock:
            self._state.reserved_root_cutoffs.pop(run_id, None)
            if self._state.root_slot != run_id or run_id in self._state.runs:
                return
            callbacks = self._release_root_slot_locked()
        publish_control_wakes(callbacks)

    def _release_root_slot_locked(self) -> tuple[Callable[[], None], ...]:
        self._state.root_slot = None
        self._state.root_start = None
        self._input_changed.notify_all()
        callbacks = tuple(self._root_observers.values())
        self._root_observers.clear()
        return callbacks

    def subscribe_root_release(
        self, run_id: str, callback: Callable[[], None]
    ) -> Callable[[], None]:
        token = object()
        with self._lock:
            pending = self._state.root_slot == run_id
            if pending:
                self._root_observers[token] = callback
        if not pending:
            publish_control_wakes((callback,))

        def unsubscribe() -> None:
            with self._lock:
                self._root_observers.pop(token, None)

        return unsubscribe

    def subscribe_activation(self, run_id: str, callback: Callable[[], None]) -> Callable[[], None]:
        token = object()
        with self._lock:
            run = self._state.runs.get(run_id)
            pending = run is not None and not run.execution_admitted and run.ending_request is None
            if pending:
                self._activation_observers.setdefault(run_id, {})[token] = callback
        if not pending:
            publish_control_wakes((callback,))

        def unsubscribe() -> None:
            with self._lock:
                callbacks = self._activation_observers.get(run_id)
                if callbacks is not None:
                    callbacks.pop(token, None)
                    if not callbacks:
                        self._activation_observers.pop(run_id, None)

        return unsubscribe

    def notify_activation(self, run_id: str) -> None:
        with self._lock:
            callbacks = tuple(self._activation_observers.pop(run_id, {}).values())
        publish_control_wakes(callbacks)

    def _pop_activation_observers_locked(
        self, members: frozenset[str]
    ) -> tuple[Callable[[], None], ...]:
        callbacks: list[Callable[[], None]] = []
        for run_id in members:
            callbacks.extend(self._activation_observers.pop(run_id, {}).values())
        return tuple(callbacks)

    def admit_execution(self, run_id: str, *, handle: object) -> ProgressionTicket | None:
        """Transfer a confirmed running gate to its first actual business owner."""
        with self._lock:
            run = self._run(run_id)
            if (
                run.execution_admitted
                or run.ending_request is not None
                or _execution_blocked(self._state, run_id)
            ):
                return None
            run.execution_admitted = True
            return self._reserve_progression(run_id, handle=handle)

    def release_root_slot(self, root_run_id: str) -> bool:
        """Release a sealed tree's slot without discarding its outstanding records."""
        with self._lock:
            state = self._state
            if state.root_slot != root_run_id or root_run_id not in state.runs:
                return False
            members = _member_ids(state, root_run_id)
            if not self.retirement.execution_exited(members):
                return False
            if any(item.run_id in members for item in state.resource_uses.values()):
                return False
            callbacks = self._release_root_slot_locked()
        publish_control_wakes(callbacks)
        return True

    def confirm_cleanup(self, run_id: str, *, source_revision: int) -> bool:
        """Retire original result admission only after exact domain proof and actual scope exit."""
        _revision(source_revision)
        with self._lock:
            run = self._run(run_id)
            if run.cleanup_settled or not run.terminal_committed:
                return False
            members = _member_ids(self._state, run_id)
            if any(self._run(key).progression is not None for key in members):
                return False
            if _unflushed_local_guards(self._state, members) or _has_responsibilities(
                self._state, members, queries=False
            ):
                return False
            if any(key != run_id and not self._run(key).cleanup_settled for key in members):
                return False
            if any(
                resource.run_id in members and not resource.closed
                for resource in self._state.resources.values()
            ):
                return False
            if any(
                device.run_id in members or device.branch_run_id in members
                for device in self._state.devices.values()
            ):
                return False
            if any(use.run_id in members for use in self._state.resource_uses.values()):
                run.query_exit_waiting = True
                return False
            run.query_exit_waiting = False
            run.cleanup_settled = True
            return True

    def snapshot(
        self, run_id: str, *, on_input_settled: Callable[[str], None] | None = None
    ) -> ControlSnapshot:
        """Observe local obligations and arm a cleanup wake before observed inputs can settle."""
        with self._lock:
            result = _control_snapshot(self._state, run_id)
            if on_input_settled is not None and result.unflushed_local_guards:
                self.calls.wait_for_terminal_input(run_id, on_input_settled)
            return result

    def find_snapshot(self, run_id: str) -> ControlSnapshot | None:
        """Read live control only; canonical history never recreates a local owner."""
        with self._lock:
            return _control_snapshot(self._state, run_id) if run_id in self._state.runs else None

    def find_diagnostic_role(self, run_id: str) -> bool | None:
        """Read live membership and diagnostic role in one critical section.

        Missing or retired members return None, never an ordinary role. The
        role describes local ownership, not execution permission.
        """
        with self._lock:
            run = self._state.runs.get(run_id)
            if run is None:
                return None
            return run.diagnostic_generation is not None

    def acquire_query_resource(self, resource_id: str, *, run_id: str | None) -> ResourceUseTicket:
        """Keep a live query's original scope, or borrow Runtime storage for history.

        Selection and resource admission share the same lock with retirement.
        This grants an actual read responsibility, never execution permission.
        """
        with self._lock:
            scope = run_id if run_id in self._state.runs else None
            return self.resources._acquire_resources((resource_id,), run_id=scope, purpose="query")

    def release_query_resource(self, ticket: ResourceUseTicket) -> str | None:
        """Consume one verified cleanup wait on the last actual query's original scope."""
        with self._lock:
            if not self.resources.release_resources(ticket):
                return None
            if (
                self._state.query_exit_waiting
                and ticket.purpose == "query"
                and not any(use.purpose == "query" for use in self._state.resource_uses.values())
            ):
                self._state.query_exit_waiting = False
                return self.runtime_id
            if (
                self._state.closing
                and ticket.purpose == "query"
                and any(
                    resource.sealed
                    and not resource.closed
                    and not resource.users
                    and resource.close_ticket is None
                    for resource_id in ticket.resource_ids
                    if (resource := self._state.resources.get(resource_id)) is not None
                )
            ):
                return self.runtime_id
            if ticket.run_id is None:
                return None
            if ticket.run_id not in self._state.runs or ticket.purpose != "query":
                return None
            for scope_id in _ancestor_ids(self._state, ticket.run_id):
                scope = self._run(scope_id)
                if not scope.query_exit_waiting:
                    continue
                if any(
                    _is_descendant(self._state, use.run_id, scope_id)
                    for use in self._state.resource_uses.values()
                ):
                    continue
                scope.query_exit_waiting = False
                return scope_id
            return None

    def runtime_cleanup_ready(self) -> bool:
        """Check final local users and retain only a genuine Runtime query-exit dependency."""
        with self._lock:
            state = self._state
            state.query_exit_waiting = False
            if (
                not state.closing
                or state.runs
                or state.invocations
                or state.dispatches
                or state.controls
                or state.constructions
                or state.unflushed_local_guards
                or any(use.purpose != "query" for use in state.resource_uses.values())
            ):
                return False
            if state.resource_uses:
                state.query_exit_waiting = True
                return False
            return True

    def run_ids(self) -> tuple[str, ...]:
        """Read local registered identities; canonical historical membership belongs to storage."""
        with self._lock:
            return tuple(self._state.runs)

    def current_run_ids(self) -> tuple[str, ...]:
        """Return only the tree with current execution authority, excluding retained cleanup."""
        with self._lock:
            root = self._state.root_slot
            if root is not None:
                return (
                    tuple(sorted(_member_ids(self._state, root)))
                    if self.is_current_run(root)
                    else ()
                )
            return tuple(key for key in self._state.runs if self.is_current_run(key))

    def parent_run_id(self, run_id: str) -> str | None:
        """Read immutable local ancestry without storage or a duplicate parent registry."""
        with self._lock:
            return self._run(run_id).parent_id

    def child_run_ids(self, run_id: str) -> tuple[str, ...]:
        """Read currently registered direct children under the same control snapshot."""
        with self._lock:
            return tuple(self._state.children.get(run_id, ()))

    def is_in_scope(self, run_id: str, ancestor_run_id: str) -> bool:
        """Check registered membership only; this grants no dispatch authority."""
        with self._lock:
            return run_id in self._state.runs and ancestor_run_id in _ancestor_ids(
                self._state, run_id
            )

    def restore_runtime_budget(self, budget: ControlBudget) -> None:
        """Adopt the original global anomaly budget before ingress, without renewing it."""
        if budget.scope_id != self.runtime_id or budget.purpose != "recovery":
            raise ValueError("Runtime recovery budget belongs to another scope.")
        self._budgets[(budget.scope_id, budget.purpose)] = budget

    def reserve_budget(
        self,
        scope_id: str,
        purpose: BudgetPurpose,
        *,
        started_at: str,
        deadline_at: str,
        attempt_limit: int,
    ) -> ControlBudget:
        """Fix the first budget and allow later callers only to tighten its upper bound."""
        _identity(scope_id)
        if (
            purpose not in {"cleanup", "recovery"}
            or type(attempt_limit) is not int
            or attempt_limit < 1
        ):
            raise ValueError("A finite control purpose and positive attempt limit are required.")
        started_at = normalize_iso(started_at, "ControlBudget.started_at")
        deadline_at = normalize_iso(deadline_at, "ControlBudget.deadline_at")
        if deadline_at < started_at:
            raise ValueError("A control deadline cannot precede its original start.")
        with self._lock:
            key = scope_id, purpose
            if (original := self._budgets.get(key)) is None:
                original = ControlBudget(
                    f"budget-{self._next()}",
                    scope_id,
                    purpose,
                    started_at,
                    deadline_at,
                    attempt_limit,
                )
            else:
                original = replace(
                    original,
                    deadline_at=min(original.deadline_at, deadline_at),
                    attempt_limit=min(original.attempt_limit, attempt_limit),
                )
            self._budgets[key] = original
            return original

    def read_budget(self, scope_id: str, purpose: BudgetPurpose) -> ControlBudget | None:
        """Read the original budget without starting or extending any work."""
        with self._lock:
            return self._budgets.get((scope_id, purpose))

    def claim_budget_attempt(
        self, scope_id: str, purpose: BudgetPurpose, *, now: str
    ) -> ControlBudget | None:
        """Consume one automatic attempt before external I/O, never after a caller timeout."""
        now = normalize_iso(now, "ControlBudget.now")
        with self._lock:
            key = scope_id, purpose
            budget = self._budgets[key]
            if (
                budget.deadline_delivered
                or now >= budget.deadline_at
                or budget.attempts >= budget.attempt_limit
            ):
                return None
            budget = replace(budget, attempts=budget.attempts + 1)
            self._budgets[key] = budget
            return budget

    def deliver_budget_deadline(self, budget: ControlBudget, *, now: str) -> bool:
        """Consume the original one-shot expiry without granting another automatic attempt."""
        now = normalize_iso(now, "ControlBudget.now")
        with self._lock:
            key = budget.scope_id, budget.purpose
            current = self._budgets.get(key)
            if (
                current is None
                or current.budget_id != budget.budget_id
                or current.deadline_at != budget.deadline_at
            ):
                return False
            if current.deadline_delivered or now < current.deadline_at:
                return False
            self._budgets[key] = replace(current, deadline_delivered=True)
            return True

    def restore_budget_deadline(self, budget: ControlBudget) -> None:
        """Revert an unaccepted one-shot expiry when worker submission fails."""
        with self._lock:
            key = budget.scope_id, budget.purpose
            current = self._budgets.get(key)
            if (
                current is not None
                and current.budget_id == budget.budget_id
                and current.deadline_at == budget.deadline_at
                and current.deadline_delivered
            ):
                self._budgets[key] = replace(current, deadline_delivered=False)

    def is_owned_thread(self, thread_id: int) -> bool:
        """Recognize actual local work; unknown outcomes retain duties without inventing a
        thread.
        """
        with self._lock:
            return (
                thread_id in self._state.construction_threads.values()
                or thread_id in self._state.control_threads.values()
                or thread_id in self._state.resource_use_threads.values()
                or any(call.thread_id == thread_id for call in self._state.invocations.values())
                or any(
                    item.ticket.thread_id == thread_id for item in self._state.dispatches.values()
                )
                or any(run.progression_thread_id == thread_id for run in self._state.runs.values())
                or any(
                    resource.close_thread_id == thread_id
                    for resource in self._state.resources.values()
                )
                or self.work.owns_thread(thread_id)
            )

    def mark_recovery_activity(self, run_id: str, *, require_refresh: bool = False) -> bool:
        """Mark recovery activity on the owning root and optionally queue a refresh token."""
        with self._lock:
            run = self._state.runs.get(run_id)
            if run is None:
                return False
            root = self._state.runs.get(run.root_id)
            if root is None:
                return False
            root.recovery_activity = True
            if require_refresh and root.terminal is None and not root.closing:
                root.recovery_refresh_token = self._next()
                return True
            return False

    def recovery_refresh_state(self, root_id: str) -> tuple[bool, int | None]:
        """Read root recovery activity and any unacknowledged refresh token."""
        with self._lock:
            root = self._state.runs.get(root_id)
            if root is None or root.terminal is not None or root.closing:
                return False, None
            return root.recovery_activity, root.recovery_refresh_token

    def clear_recovery_refresh(
        self, root_id: str, token: int | None, *, clear_activity: bool = False
    ) -> None:
        """Clear the observed refresh token and reset activity when no causes or fences remain."""
        with self._lock:
            root = self._state.runs.get(root_id)
            if root is None:
                return
            if root.recovery_refresh_token == token:
                root.recovery_refresh_token = None
            if (
                clear_activity
                and root.recovery_refresh_token is None
                and "recovery" not in root.cutoff_kinds
                and not any(
                    device.fenced and _is_descendant(self._state, device.run_id, root_id)
                    for device in self._state.devices.values()
                )
            ):
                root.recovery_activity = False

    def pending_reconciliation_members(self, root_id: str) -> tuple[str, ...]:
        """Return only root-tree members with pending commits, acceptances, or calls to settle."""
        with self._lock:
            state = self._state
            if root_id not in state.runs:
                return ()
            members: dict[str, None] = {}
            for call in state.invocations.values():
                if (call.returned or (call.sealed and not call.dispatched)) and _is_descendant(
                    state, call.ticket.run_id, root_id
                ):
                    members[call.ticket.run_id] = None
            return tuple(members)

    def active_observers(self, root_id: str) -> tuple[ControlSnapshot, ...]:
        """Return snapshots only for confirmed, active, non-blocked observers in root_id's tree."""
        with self._lock:
            state = self._state
            root = state.runs.get(root_id)
            if (
                root is None
                or root.closing
                or root.terminal is not None
                or "recovery" in root.cutoff_kinds
                or state.closing
            ):
                return ()
            observers: list[ControlSnapshot] = []
            stack = [root_id]
            while stack:
                key = stack.pop()
                run = state.runs[key]
                if run.closing or "recovery" in run.cutoff_kinds:
                    continue
                if run.terminal is None and not run.cleanup_settled:
                    observers.append(_control_snapshot(state, key))
                stack.extend(state.children.get(key, ()))
            return tuple(observers)

    def tree_members(self, root_id: str) -> tuple[tuple[str, str | None, bool], ...]:
        """Read live ancestry and cleanup ownership together, including concurrent retirement."""
        with self._lock:
            if root_id not in self._state.runs:
                return ()
            return tuple(
                (key, self._state.runs[key].parent_id, self._state.runs[key].cleanup_settled)
                for key in sorted(_member_ids(self._state, root_id))
            )

    def _scope_closing(self, run_id: str) -> bool:
        return self._state.closing or any(
            self._state.runs[item].closing for item in _ancestor_ids(self._state, run_id)
        )

    def _commit_end_request_locked(
        self,
        run_id: str,
        *,
        status: TerminalStatus,
        original: object,
        reason: str,
    ) -> object | None:
        run = self._run(run_id)
        if status != "succeeded":
            self.cutoff(
                run_id,
                kind="cancel" if status == "cancelled" else "close",
                reason=reason,
                event_id=f"end:{run_id}:{status}",
            )
        if run.terminal is not None:
            return run.ending_request
        if run.ending_status is not None and (
            run.ending_status != "succeeded" or status == "succeeded"
        ):
            return run.ending_request
        if status == "succeeded" and _execution_blocked(self._state, run_id):
            return None
        run.ending_status = status
        run.ending_request = original
        return original

    def retain_end_request(
        self,
        run_id: str,
        *,
        status: TerminalStatus,
        original: object,
        reason: str,
        expected_generation: int | None = None,
        source_revision: int | None = None,
    ) -> object | None:
        """Retain one immutable ending input; only a later control input may replace
        unclaimed success.
        """
        if status not in {"succeeded", "failed", "cancelled"}:
            raise ValueError("An ending request requires a terminal candidate status.")
        with self._lock:
            if (
                expected_generation is not None
                and expected_generation != self._generation(run_id)
                or source_revision is not None
                and _unflushed_local_guards(self._state, _member_ids(self._state, run_id))
            ):
                return None
            return self._commit_end_request_locked(
                run_id, status=status, original=original, reason=reason
            )

    def retain_deadline_end_request(
        self,
        run_id: str,
        *,
        original: object,
        reason: str,
        deadline: DeadlineExpiry,
    ) -> object | None:
        """Atomically verify deadline eligibility and retain the ending under one control lock."""
        with self._lock:
            run = self._state.runs.get(run_id)
            if run is None or run.terminal is not None or self._scope_closing(run_id):
                return None
            if self._generation(run_id) < deadline.generation:
                return None
            if (
                not deadline.hard
                and self.hooks is not None
                and self.hooks.clocks.is_blocked_locked(
                    run_id, deadline.due_at, deadline.budget_version
                )
            ):
                return None
            return self._commit_end_request_locked(
                run_id, status="failed", original=original, reason=reason
            )

    def end_request(self, run_id: str) -> object | None:
        """Read an original pending ending input without granting terminal authority."""
        with self._lock:
            return self._run(run_id).ending_request

    def retire_end_request(self, run_id: str, original: object) -> bool:
        """Drop a committed or definitely unqualified candidate, never an unknown terminal."""
        with self._lock:
            run = self._run(run_id)
            if run.ending_request is not original:
                return False
            if run.terminal is not None and not run.terminal_committed:
                return False
            run.ending_request = None
            run.ending_status = None
            return True

    def cutoff(
        self,
        run_id: str | None = None,
        *,
        kind: CutoffKind,
        reason: str,
        event_id: str | None = None,
        close_scope: Literal["local", "scene"] = "local",
    ) -> CutoffResult:
        """Seal a subtree immediately and return original lock-free control targets.

        Recovery without an event ID is a new input. It cannot reopen cancel or close.
        Closing a committed terminal preserves its root generation and sibling authority.
        Runtime Close also seals factories without a Run and releases all device leases.
        """
        if kind not in {"cancel", "recovery", "close"}:
            raise ValueError("Unknown cutoff kind.")
        _identity(reason)
        if event_id is not None:
            _identity(event_id)
        with self._lock:
            event = event_id or (str(self._next()) if kind == "recovery" else kind)
            members = _member_ids(self._state, run_id)
            roots = {self._run(item).root_id for item in members}
            targets = (run_id,) if run_id is not None else tuple(roots)
            changed_roots: set[str] = set()
            for target in targets:
                run = self._run(target)
                new_input = (
                    run.cutoff_events.get(kind) != event
                    if kind == "recovery"
                    else kind not in run.cutoff_kinds
                )
                if new_input:
                    if kind != "close" or not run.terminal_committed:
                        changed_roots.add(run.root_id)
                    run.cutoff_events[kind] = event
                run.cutoff_kinds.add(kind)
                run.blocked = True
                run.closing = run.closing or kind == "close"
                run.cutoff_reason = reason
            for root_id in changed_roots:
                self._run(root_id).generation += 1
                if self.hooks is not None:
                    self.hooks.preempt(root_id)
            if run_id is None:
                self._state.blocked = True
            if kind == "recovery":
                for root_id in roots:
                    root = self._run(root_id)
                    root.recovery_activity = True
                    root.recovery_generation += 1
            elif run_id is None and kind == "close":
                self._state.seal_runtime(close_scope)
            else:
                self.devices._fence_members(members, include_unowned=run_id is None)
            self._input_changed.notify_all()
            return CutoffResult(
                tuple((root, self._run(root).generation) for root in sorted(roots)),
                tuple(
                    self.calls._reference(c)
                    for c in self._state.invocations.values()
                    if c.ticket.run_id in members
                ),
                tuple(
                    t.construction_id
                    for t in self._state.constructions.values()
                    if run_id is None or t.run_id in members
                ),
                tuple(
                    _device_lease(self._state, key, value)
                    for key, value in self._state.devices.items()
                    if value.run_id in members
                ),
            )

    def notify(
        self,
        run_id: str,
        input_revision: int,
        *,
        purpose: Literal["input", "report_capacity"] = "input",
    ) -> NotificationTicket | None:
        """Retain a business handoff unless the original terminal commit is confirmed.

        The terminal receipt and notification admission share this lock. A
        caller's earlier fact read cannot recreate work that has no future
        business consumer; an unconfirmed ending still retains its input.
        """
        _revision(input_revision)
        if purpose not in {"input", "report_capacity"}:
            raise ValueError("Notification requires a known input or capacity purpose.")
        with self._lock:
            run = self._run(run_id)
            if run.terminal_committed:
                return None
            if purpose == "input":
                if self.hooks is not None and input_revision > run.input_revision:
                    self.hooks.input_changed(run_id, input_revision)
                run.input_revision = max(run.input_revision, input_revision)
            for ticket in self._state.notifications.values():
                if (
                    ticket.run_id == run_id
                    and ticket.purpose == purpose
                    and ticket.input_revision >= input_revision
                ):
                    return ticket
            previous = tuple(
                key
                for key, ticket in self._state.notifications.items()
                if ticket.run_id == run_id and ticket.purpose == purpose
            )
            for key in previous:
                del self._state.notifications[key]
            ticket = NotificationTicket(run_id, input_revision, self._next(), purpose)
            self._state.notifications[ticket.token] = ticket
            return ticket

    def acknowledge_notification(self, ticket: NotificationTicket) -> bool:
        """Confirm only the original handoff; newer delivery responsibility remains."""
        with self._lock:
            if self._state.notifications.get(ticket.token) != ticket:
                return False
            del self._state.notifications[ticket.token]
            return True

    def notifications(self, run_id: str) -> tuple[NotificationTicket, ...]:
        """Return exact original delivery tickets for lock-free handoff and acknowledgement."""
        with self._lock:
            self._run(run_id)
            return tuple(
                item for item in self._state.notifications.values() if item.run_id == run_id
            )

    def request_progression(
        self, run_id: str, *, handle: object
    ) -> tuple[ProgressionTicket | None, bool]:
        """Merge a requested step and publish one opaque completion handle before submission."""
        with self._lock:
            run = self._run(run_id)
            if run.terminal is not None:
                return run.progression, False
            run.progression_dirty = True
            if run.progression is not None:
                return run.progression, False
            if (
                run.ending_request is not None
                or not run.execution_admitted
                or _execution_blocked(self._state, run_id)
                or _unflushed_local_guards(self._state, _member_ids(self._state, run_id))
                or not self.calls.has_dispatch_capacity()
            ):
                return None, False
            return self._reserve_progression(run_id, handle=handle), True

    def ready_progressions_after_input(self, run_id: str | None) -> tuple[str, ...]:
        """Locate original dirty waiters whose exact fact dependency has now exited."""
        with self._lock:
            candidates = (
                tuple(self._state.runs)
                if run_id is None
                else _ancestor_ids(self._state, run_id)
                if run_id in self._state.runs
                else ()
            )
            return tuple(
                key
                for key in candidates
                if self._run(key).progression_dirty
                and self._run(key).progression is None
                and self._run(key).terminal is None
                and self._run(key).ending_request is None
                and self._run(key).execution_admitted
                and not _execution_blocked(self._state, key)
                and not _unflushed_local_guards(self._state, _member_ids(self._state, key))
                and self.calls.has_dispatch_capacity()
            )

    def _reserve_progression(self, run_id: str, *, handle: object = None) -> ProgressionTicket:
        """Reserve the original queued owner under the caller's Control lock; never execute."""
        run = self._run(run_id)
        ticket = ProgressionTicket(
            run_id, run.input_revision, self._generation(run_id), self._next(), handle
        )
        run.progression = ticket
        run.progression_started = False
        run.progression_dirty = False
        run.consumed_input_revision = ticket.input_revision
        return ticket

    def start_progression(self, ticket: ProgressionTicket) -> bool:
        """Enter the original worker once; stale generation and failed submission cannot execute."""
        with self._lock:
            run = self._run(ticket.run_id)
            if (
                run.progression != ticket
                or run.progression_started
                or run.ending_request is not None
                or not run.execution_admitted
                or _execution_blocked(self._state, ticket.run_id)
                or ticket.generation != self._generation(ticket.run_id)
                or _unflushed_local_guards(self._state, _member_ids(self._state, ticket.run_id))
                or not self.calls.has_dispatch_capacity()
            ):
                return False
            run.progression_started = True
            run.progression_thread_id = get_ident()
            return True

    def revoke_unstarted_progression(self, ticket: ProgressionTicket) -> bool:
        """Retract an unentered submission, preserving input only before terminal confirmation."""
        with self._lock:
            run = self._run(ticket.run_id)
            if run.progression != ticket or run.progression_started:
                return False
            run.progression = None
            run.progression_dirty = not run.terminal_committed
            if not run.terminal_committed:
                run.consumed_input_revision = min(
                    run.consumed_input_revision, ticket.input_revision - 1
                )
            return True

    def claim_progression(self, run_id: str) -> ProgressionTicket | None:
        """Claim the only advancement owner without calling an executor under control."""
        with self._lock:
            run = self._run(run_id)
            if (
                run.progression is not None
                or run.ending_request is not None
                or not run.execution_admitted
                or _execution_blocked(self._state, run_id)
                or _unflushed_local_guards(self._state, _member_ids(self._state, run_id))
                or not self.calls.has_dispatch_capacity()
            ):
                return None
            if run.input_revision <= run.consumed_input_revision:
                return None
            return self._reserve_progression(run_id)

    def release_progression(self, ticket: ProgressionTicket, *, started: bool = True) -> bool:
        """Return advancement and inspect new inputs atomically; failed submit restores input."""
        with self._lock:
            run = self._state.runs.get(ticket.run_id)
            if run is None or run.progression != ticket:
                return False
            run.progression = None
            run.progression_started = False
            run.progression_thread_id = None
            if not started and not run.terminal_committed:
                run.consumed_input_revision = min(
                    run.consumed_input_revision, ticket.input_revision - 1
                )
                run.progression_dirty = True
            return (
                run.ending_request is None
                and run.execution_admitted
                and not _execution_blocked(self._state, ticket.run_id)
                and not _unflushed_local_guards(
                    self._state, _member_ids(self._state, ticket.run_id)
                )
                and self.calls.has_dispatch_capacity()
                and (
                    run.progression_dirty
                    or run.input_revision > run.consumed_input_revision
                    or any(
                        t.run_id == ticket.run_id and t.purpose == "input"
                        for t in self._state.notifications.values()
                    )
                )
            )

    def reserve_terminal(
        self,
        run_id: str,
        commit_id: str,
        *,
        source_revision: int,
        generation: int,
        status: TerminalStatus,
        acceptance: AcceptanceTicket | None = None,
        expires_at: str | None = None,
        on_input_settled: Callable[[str], None] | None = None,
    ) -> TerminalTicket | None:
        """Order a fixed terminal decision locally; safety cutoff cannot replace it later."""
        _identity(commit_id)
        _revision(source_revision)
        if status not in {"succeeded", "failed", "cancelled"}:
            raise ValueError("A terminal status is required.")
        if expires_at is not None:
            expires_at = normalize_iso(expires_at, "terminal.expires_at")
        with self._lock:
            run = self._run(run_id)
            if run.terminal is not None:
                original = run.terminal
                if original.commit_id != commit_id:
                    return None
                if (original.source_revision, original.generation, original.terminal_status) != (
                    source_revision,
                    generation,
                    status,
                ):
                    raise ValueError("Terminal commit identity conflicts.")
                return original
            if generation != self._generation(run_id):
                return None
            if expires_at is not None and now_iso() >= expires_at:
                return None
            if acceptance is not None and (
                acceptance.run_id != run_id
                or acceptance.owner != self._nonce
                or not acceptance.active
            ):
                raise ValueError("Terminal acceptance must address its original pending input.")
            members = _member_ids(self._state, run_id)
            if _unflushed_local_guards(self._state, members) > int(acceptance is not None):
                if on_input_settled is not None:
                    self.calls.wait_for_terminal_input(run_id, on_input_settled)
                return None
            # Storage readers retain their real lifetime for cleanup without ordering an outcome.
            if status == "succeeded" and (
                _execution_blocked(self._state, run_id)
                or any(
                    device.run_id in members and device.fenced
                    for device in self._state.devices.values()
                )
                or _has_responsibilities_in_scope(self._state, run_id, queries=False)
            ):
                return None
            ticket = TerminalTicket(
                run_id, commit_id, source_revision, generation, status, self._next()
            )
            run.terminal = ticket
            self._input_changed.notify_all()
            return ticket

    def resolve_terminal(
        self,
        ticket: TerminalTicket,
        *,
        outcome: CommitOutcome,
        committed_revision: int | None = None,
    ) -> bool:
        """Publish a confirmed terminal or release a definitely ineffective original decision."""
        _validate_commit_outcome(outcome, committed_revision)
        with self._lock:
            run = self._run(ticket.run_id)
            if run.terminal != ticket or outcome == "unknown":
                return False
            if run.terminal_committed:
                return outcome == "committed"
            self.abandoned._forget_terminal_write_locked(ticket)
            if outcome == "committed":
                assert committed_revision is not None
                run.terminal_committed = True
                run.progression_dirty = False
                for token, notification in tuple(self._state.notifications.items()):
                    if notification.run_id == ticket.run_id:
                        del self._state.notifications[token]
            else:
                run.terminal = None
            return True

    def release_scope(
        self, run_id: str, *, generation: int, source_revisions: tuple[tuple[str, int], ...]
    ) -> bool:
        """Release only recovery containment, independently of retained device fences."""
        _validate_scope_evidence(source_revisions)
        with self._lock:
            run = self._run(run_id)
            members = _member_ids(self._state, run.root_id)
            if run.cutoff_kinds != {"recovery"} or self._state.blocked or self._state.closing:
                return False
            if None in self._ingress_backpressure or self._ingress_backpressure.intersection(
                members
            ):
                return False
            if generation != self._generation(run_id) or not _same_members(
                members, source_revisions
            ):
                return False
            if _unflushed_local_guards(self._state, members) or _has_responsibilities(
                self._state, members, children=False, reports=False, queries=False
            ):
                return False
            if run.terminal is not None or run.closing:
                return False
            if any(
                (self._run(item).terminal is not None or self._run(item).ending_request is not None)
                and not self._run(item).terminal_committed
                for item in members
            ):
                return False
            run.cutoff_kinds.clear()
            run.cutoff_events.clear()
            run.blocked = False
            return True

    def _next(self) -> int:
        self._state.sequence += 1
        return self._nonce + (self._state.sequence << 128)

    def _run(self, run_id: str) -> _Run:
        return self._state.runs[run_id]

    def _generation(self, run_id: str) -> int:
        return self._run(self._run(run_id).root_id).generation

    def _trim(self, values: dict[_K, _T]) -> None:
        while len(values) > self._acceptance_limit:
            del values[next(iter(values))]
