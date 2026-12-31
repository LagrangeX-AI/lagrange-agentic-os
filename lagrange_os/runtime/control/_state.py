"""Control values and private metadata; only RuntimeControl mutates the latter."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event, Lock
from typing import Literal

from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.runtime.control.incoming import IsolationRelease, IsolationSource

CallKind = Literal["invoke", "plan", "query", "read", "verification"]
AcceptanceDisposition = Literal["committed", "duplicate", "stale", "rejected", "unknown"]
CommitOutcome = Literal["committed", "not_committed", "conflict", "unknown"]
TerminalStatus = Literal["succeeded", "failed", "cancelled"]
CutoffKind = Literal["cancel", "recovery", "close"]


@dataclass(frozen=True)
class InvocationRequest:
    """Original call identity and an opaque handle used only outside control.

    A synchronous Tool may omit operation_id. Resource IDs name actual users;
    the handle never receives callbacks from this module.
    """

    call_id: str
    run_id: str
    execution_id: str
    activation_id: str
    intent_commit_id: str
    kind: CallKind
    control_handle: object = field(repr=False, compare=False)
    source_revision: int = field(kw_only=True)
    operation_id: str | None = None
    device_id: str | None = None
    dispatch_epoch: int | None = None
    resource_ids: tuple[str, ...] = ()
    dispatch_token: int | None = None
    dispatch_deadline: float | None = None
    blocks_hook_freeze: bool = False
    verification_target_run_id: str | None = None
    effect_verification: bool = False
    delegation_ack: bool = False
    diagnostic_action_id: str | None = None


@dataclass(frozen=True)
class DispatchTicket:
    """Capacity owned by one actual Action handler, before its first invocation exists."""

    run_id: str
    execution_id: str
    generation: int
    token: int
    thread_id: int
    deadline: float | None = None


@dataclass(frozen=True)
class InvocationTicket:
    """Original preparation, bound to its root generation and unique token."""

    call_id: str
    run_id: str
    generation: int
    token: int


@dataclass(frozen=True)
class InvocationReference:
    """Original call with its actual return and reporting responsibility."""

    ticket: InvocationTicket
    request: InvocationRequest
    dispatched: bool
    returned: bool
    sealed: bool
    reporting_only: bool = False

    def stop_control_id(self, *, phase_by_return: bool) -> str:
        """Name the Stop duty owned by this exact invocation snapshot."""
        base = f"stop:{self.ticket.call_id}"
        if not self.dispatched:
            return base
        if not phase_by_return or self.returned:
            return f"{base}:operation"
        phase = "submit" if self.request.kind == "verification" else "call"
        return f"{base}:{phase}"


@dataclass
class _InputUse:
    active: bool = True


@dataclass(frozen=True)
class AcceptanceTicket:
    """Actual local input guard, released once when its original reaches a durable owner."""

    run_id: str | None
    call_id: str | None
    token: int
    owner: int = field(default=0, repr=False)
    use: _InputUse = field(default_factory=_InputUse, compare=False, repr=False)

    @property
    def active(self) -> bool:
        return self.use.active


@dataclass(frozen=True)
class ControlLease:
    """A safety call using capacity independent of ordinary invocations."""

    control_id: str
    invocation: InvocationReference
    token: int
    kind: Literal["stop", "query"] = "stop"


@dataclass(frozen=True)
class ConstructionTicket:
    """An owned factory reservation preceding the actual factory call."""

    construction_id: str
    run_id: str | None
    generation: int | None
    token: int
    resource_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ConstructionResult:
    """Returned resources are registered even when publication was revoked."""

    publish: bool
    resource_ids: tuple[str, ...]


@dataclass(frozen=True)
class ConstructionSnapshot:
    """Actual factory execution and transferred resource users, without callbacks."""

    ticket: ConstructionTicket
    thread_id: int | None
    registered_resource_ids: tuple[str, ...]


@dataclass(frozen=True)
class ResourceCloseTicket:
    """Unique ownership of one actual close attempt."""

    resource_id: str
    token: int


@dataclass(frozen=True)
class ResourceUseTicket:
    """Actual non-dispatch resource use, including storage I/O and original commit lookup."""

    resource_ids: tuple[str, ...]
    run_id: str | None
    token: int
    purpose: Literal["use", "query", "software"] = "use"


@dataclass(frozen=True)
class ResourceSnapshot:
    """Actual local resource use and closure, separate from business settlement."""

    resource_id: str
    run_id: str | None
    sealed: bool
    closed: bool
    user_count: int
    close_ticket: ResourceCloseTicket | None
    handle: object = field(default=None, repr=False, compare=False)
    close_attempts: int = 0
    close_thread_id: int | None = None
    first_outcome: object = field(default=None, repr=False, compare=False)
    latest_outcome: object = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class RecoveryDispatch:
    """Retain the original restriction while one approved device invocation owns the next epoch."""

    source: tuple[str, str]
    epoch: int
    revision: int
    operation_id: str

    def follows(self, call: _Invocation) -> bool:
        return (
            call.returned
            and (call.request.run_id, call.request.operation_id) == self.source
            and call.request.dispatch_epoch == self.epoch
        )


@dataclass(frozen=True)
class DeviceLease:
    """Local ownership generation, dispatch epoch and fence version."""

    device_id: str
    run_id: str | None
    generation: int | None
    dispatch_epoch: int
    fence_revision: int
    ready: bool = False
    resource_ids: tuple[str, ...] = ()
    fenced: bool = False
    branch_run_id: str | None = None
    fence_reasons: tuple[str, ...] = ()
    fenced_operation: tuple[str, str] | None = None
    isolation_id: str | None = None
    isolation_release: IsolationRelease | None = None
    recovery_dispatch: RecoveryDispatch | None = None

    @property
    def fenced_executions(self) -> tuple[tuple[str, int], ...]:
        """The same owner may need both its original and its approved response to finish."""
        if self.fenced_operation is None:
            return ()
        actions = ((self.fenced_operation[1], self.fenced_epoch),)
        recovery = self.recovery_dispatch
        if recovery and recovery.source == self.fenced_operation:
            return (*actions, (recovery.operation_id, self.dispatch_epoch))
        return actions

    @property
    def fenced_epoch(self) -> int:
        recovery = self.recovery_dispatch
        if recovery and recovery.source == self.fenced_operation:
            return recovery.epoch
        return self.dispatch_epoch


@dataclass(frozen=True)
class ProgressionTicket:
    """The sole Run advancement owner and the input it actually claimed."""

    run_id: str
    input_revision: int
    generation: int
    token: int
    handle: object = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class NotificationTicket:
    """Original planning input or capacity wait, retained until an actual handoff."""

    run_id: str
    input_revision: int
    token: int
    purpose: Literal["input", "report_capacity"] = "input"


@dataclass(frozen=True)
class TerminalTicket:
    """Locally ordered final decision; only committed storage publishes it."""

    run_id: str
    commit_id: str
    source_revision: int
    generation: int
    terminal_status: TerminalStatus
    token: int


@dataclass(frozen=True)
class DeadlineExpiry:
    """Original deadline identity verified atomically under RuntimeControl before cutoff."""

    due_at: str
    generation: int
    budget_version: int = 0
    hard: bool = False


@dataclass(frozen=True)
class ControlSnapshot:
    """Bounded permission metadata, never an alternative RunState."""

    run_id: str
    root_run_id: str
    generation: int
    blocked: bool
    recovery_blocked: bool
    closing: bool
    fenced_device_ids: tuple[str, ...]
    unflushed_local_guards: int
    input_guard_owners: tuple[str | None, ...]
    invocation_owners: tuple[tuple[str, str], ...]
    inflight_invocation_ids: tuple[str, ...]
    pending_control_owners: tuple[tuple[str, str], ...]
    construction_owners: tuple[tuple[str, str], ...]
    dispatch_owners: tuple[tuple[str, str], ...]
    terminal: TerminalTicket | None
    terminal_committed: bool
    progression: ProgressionTicket | None
    notification_tokens: tuple[int, ...]
    cleanup_settled: bool = False
    ending_requested: bool = False
    execution_admitted: bool = True
    effect_answer_token: int | None = None


@dataclass(frozen=True)
class CutoffResult:
    """Sealed scopes and original obligations for lock-free stop orchestration."""

    generations: tuple[tuple[str, int], ...]
    invocations: tuple[InvocationReference, ...]
    construction_ids: tuple[str, ...]
    devices: tuple[DeviceLease, ...]


@dataclass
class _Run:
    parent_id: str | None
    root_id: str
    generation: int = 1
    blocked: bool = False
    closing: bool = False
    cutoff_reason: str | None = None
    cutoff_kinds: set[CutoffKind] = field(default_factory=set)
    cutoff_events: dict[CutoffKind, str] = field(default_factory=dict)
    unflushed_local_guards: int = 0
    execution_admitted: bool = True
    input_revision: int = 0
    consumed_input_revision: int = -1
    progression: ProgressionTicket | None = None
    progression_started: bool = False
    progression_thread_id: int | None = None
    progression_dirty: bool = False
    terminal: TerminalTicket | None = None
    terminal_committed: bool = False
    ending_status: TerminalStatus | None = None
    ending_request: object = None
    force_releasing: bool = False
    cleanup_settled: bool = False
    recovery_generation: int = 0
    recovery_activity: bool = False
    recovery_refresh_token: int | None = None
    effect_answer_token: int | None = None
    query_exit_waiting: bool = False
    diagnostic_generation: int | None = None
    diagnostic_actions: dict[str, int] = field(default_factory=dict)
    # Outstanding by child ID. A non-null value owns its opaque registration submission.
    child_spawns: dict[str, object | None] = field(default_factory=dict)
    unresolved_spawn_writes: dict[str, object] = field(default_factory=dict)


@dataclass
class _Dispatch:
    ticket: DispatchTicket
    call_id: str | None = None


@dataclass
class _Invocation:
    ticket: InvocationTicket
    request: InvocationRequest
    dispatched: bool = False
    returned: bool = False
    acceptance: AcceptanceTicket | None = None
    intent_revision: int | None = None
    sealed: bool = False
    thread_id: int | None = None
    reporting_only: bool = False
    verification_result_confirmed: bool = False
    return_recorded: bool = False
    read_query: tuple[str, str] | None = None


@dataclass
class _Resource:
    run_id: str | None
    users: set[int] = field(default_factory=set)
    sealed: bool = False
    closed: bool = False
    close_ticket: ResourceCloseTicket | None = None
    handle: object = field(default=None, repr=False, compare=False)
    close_attempts: int = 0
    close_thread_id: int | None = None
    first_outcome: object = field(default=None, repr=False, compare=False)
    latest_outcome: object = field(default=None, repr=False, compare=False)


class PhysicalRevision:
    """Give each physical revision a one-way revocation signal for Control."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.value = 0
        self._revoked = Event()
        self._last_disconnect = -1

    def advance(self, *, disconnected: bool = False) -> int:
        """Revoke the previous version before changing any local physical facts."""
        with self.lock:
            self._revoked.set()
            self.value += 1
            self._revoked = Event()
            if disconnected:
                self._last_disconnect = self.value
            return self.value

    def publication(self, revision: int) -> tuple[Event | None, int]:
        """Capture the original proof and disconnect watermark outside the Control lock."""
        with self.lock:
            return self._revoked if self.value == revision else None, self._last_disconnect

    def current_publication(self) -> tuple[int, Event, int]:
        """Capture the current physical revision, revocation event and disconnect watermark."""
        with self.lock:
            return self.value, self._revoked, self._last_disconnect


@dataclass
class _Device:
    run_id: str | None
    dispatch_epoch: int
    fence_reasons: set[str] = field(default_factory=set)
    fence_revision: int = 0
    isolation_id: str | None = None
    isolation_release: IsolationRelease | None = None
    isolated_anomalies: dict[str, IsolationSource] = field(default_factory=dict)
    reconnect_sources: frozenset[IsolationSource] = frozenset()
    ready: bool = False
    resource_ids: tuple[str, ...] = ()
    branch_run_id: str | None = None
    physical_readiness: tuple[int, bool] | None = None
    physical_clock: PhysicalRevision | None = None
    physical_revoked: Event | None = None
    last_disconnect: int = -1
    fenced_operation: tuple[str, str] | None = None
    query_invocations: tuple[InvocationReference, ...] = ()

    recovery_dispatch: RecoveryDispatch | None = None

    def permits_response(self, source: tuple[str, str]) -> bool:
        return (
            self.fenced_operation == source
            and self.fence_reasons == {"operation"}
            and not self.physically_fenced
            and self.isolation_release is None
        )

    @property
    def current_release(self) -> IsolationRelease | None:
        """A new fence can retain the same hold. Never extend the decision's original scope."""
        decision = self.isolation_release
        if decision is None or decision.isolation_id == self.isolation_id:
            return decision
        if any(
            source.hold_id in self.isolated_anomalies
            for source in decision.sources
            if source.hold_id
        ):
            return decision
        return None

    @property
    def fenced(self) -> bool:
        return bool(self.fence_reasons) or self.physically_fenced

    @property
    def physically_fenced(self) -> bool:
        if self.physical_clock is None or self.physical_readiness is None:
            return False
        # A newer physical transition permanently signals this publication's revocation.
        return self.physical_revoked is None or self.physical_revoked.is_set()


@dataclass
class _State:
    sequence: int = 0
    close_scope: Literal["local", "scene"] | None = None
    query_exit_waiting: bool = False
    anomaly_ingress_sealed: bool = False
    blocked: bool = False
    root_slot: str | None = None
    reserved_root_cutoffs: dict[str, str] = field(default_factory=dict)
    root_start: tuple[str | None, str, int] | None = None
    revoked_starts: dict[str, tuple[str, int, str | None]] = field(default_factory=dict)
    runs: dict[str, _Run] = field(default_factory=dict)
    children: dict[str, dict[str, None]] = field(default_factory=dict)
    invocations: dict[str, _Invocation] = field(default_factory=dict)
    dispatches: dict[int, _Dispatch] = field(default_factory=dict)
    invocation_returns: dict[int, AcceptanceTicket] = field(default_factory=dict)
    unflushed_local_guards: int = 0
    terminal_input_waiters: dict[str, Callable[[str], None]] = field(default_factory=dict)
    controls: dict[str, ControlLease] = field(default_factory=dict)
    control_threads: dict[int, int] = field(default_factory=dict)
    control_returns: dict[int, AcceptanceTicket] = field(default_factory=dict)
    control_claims: dict[str, ControlLease] = field(default_factory=dict)
    constructions: dict[str, ConstructionTicket] = field(default_factory=dict)
    construction_threads: dict[int, int] = field(default_factory=dict)
    construction_resources: dict[int, dict[str, None]] = field(default_factory=dict)
    construction_borrowed: dict[int, set[str]] = field(default_factory=dict)
    construction_results: dict[int, ConstructionResult] = field(default_factory=dict)
    finished_constructions: dict[str, ConstructionTicket] = field(default_factory=dict)
    resources: dict[str, _Resource] = field(default_factory=dict)
    resource_uses: dict[int, ResourceUseTicket] = field(default_factory=dict)
    resource_use_threads: dict[int, int] = field(default_factory=dict)
    devices: dict[str, _Device] = field(default_factory=dict)
    device_epochs: dict[str, int] = field(default_factory=dict)
    notifications: dict[int, NotificationTicket] = field(default_factory=dict)

    def seal_runtime(self, scope: Literal["local", "scene"]) -> None:
        """Freeze cleanup authority on first close and release leases under the control lock."""
        if not self.closing:
            self.close_scope = scope
        # Native workers retain their resource tickets until they exit.
        for device in self.devices.values():
            device.run_id = None
            device.branch_run_id = None
            device.query_invocations = ()

    @property
    def closing(self) -> bool:
        """Both shutdown scopes seal execution and retain physical stop duties."""
        return self.close_scope is not None


def _ancestor_ids(state: _State, run_id: str) -> tuple[str, ...]:
    result = []
    current: str | None = run_id
    while current is not None:
        result.append(current)
        current = state.runs[current].parent_id
    return tuple(result)


def _is_descendant(state: _State, candidate: str | None, scope_id: str | None) -> bool:
    if candidate is None or candidate not in state.runs:
        return False
    if scope_id is None:
        return True
    current: str | None = candidate
    while current is not None:
        if current == scope_id:
            return True
        current = state.runs[current].parent_id
    return False


def _member_ids(state: _State, run_id: str | None) -> frozenset[str]:
    if run_id is None:
        return frozenset(state.runs)
    if run_id not in state.runs:
        raise KeyError(run_id)
    members: set[str] = set()
    stack = [run_id]
    while stack:
        current = stack.pop()
        members.add(current)
        stack.extend(state.children.get(current, ()))
    return frozenset(members)


def _scope_blocked(state: _State, run_id: str | None) -> bool:
    if state.blocked or state.closing:
        return True
    return run_id is not None and any(
        state.runs[key].blocked or state.runs[key].closing or state.runs[key].terminal is not None
        for key in _ancestor_ids(state, run_id)
    )


def _diagnostic_scope(state: _State, run_id: str) -> bool:
    run = state.runs[run_id]
    root = state.runs[run.root_id]
    return bool(
        not state.blocked
        and not state.closing
        and root.cutoff_kinds == {"recovery"}
        and root.terminal is None
        and root.ending_request is None
        and all(
            not state.runs[key].closing
            and state.runs[key].terminal is None
            and (key == run_id or state.runs[key].ending_request is None)
            and state.runs[key].cutoff_kinds <= {"recovery"}
            for key in _ancestor_ids(state, run_id)
        )
    )


def _execution_blocked(state: _State, run_id: str | None) -> bool:
    if run_id is not None:
        run = state.runs[run_id]
        if run.diagnostic_generation is not None:
            return not (
                run.diagnostic_generation == state.runs[run.root_id].generation
                and _diagnostic_scope(state, run_id)
            )
    return _scope_blocked(state, run_id)


def _diagnostic_action(state: _State, run_id: str, action_id: str | None) -> bool:
    run = state.runs[run_id]
    return (
        action_id is not None
        and run.diagnostic_actions.get(action_id) == state.runs[run.root_id].generation
        and _diagnostic_scope(state, run_id)
    )


def _unflushed_local_guards(state: _State, members: frozenset[str]) -> int:
    return state.unflushed_local_guards + sum(
        state.runs[key].unflushed_local_guards for key in members
    )


def _has_open_descendant(state: _State, scope_id: str | None) -> bool:
    if scope_id is None:
        return any(
            run.parent_id is not None and not run.terminal_committed for run in state.runs.values()
        )
    stack = list(state.children.get(scope_id, ()))
    while stack:
        child_id = stack.pop()
        if not state.runs[child_id].terminal_committed:
            return True
        stack.extend(state.children.get(child_id, ()))
    return False


def _has_responsibilities_in_scope(
    state: _State,
    scope_id: str | None,
    *,
    children: bool = True,
    reports: bool = True,
    queries: bool = True,
) -> bool:
    return (
        any(
            _is_descendant(state, c.ticket.run_id, scope_id) and (reports or not c.reporting_only)
            for c in state.invocations.values()
        )
        or any(
            _is_descendant(state, item.ticket.run_id, scope_id)
            for item in state.dispatches.values()
        )
        or any(
            _is_descendant(state, t.run_id, scope_id) and (queries or t.purpose != "query")
            for t in state.resource_uses.values()
        )
        or any(_is_descendant(state, t.run_id, scope_id) for t in state.constructions.values())
        or any(
            _is_descendant(state, t.invocation.ticket.run_id, scope_id)
            for t in state.controls.values()
        )
        or (children and _has_open_descendant(state, scope_id))
    )


def _validate_scope_evidence(revisions: tuple[tuple[str, int], ...]) -> None:
    if type(revisions) is not tuple:
        raise ValueError("Scope evidence must be an immutable revision set.")
    keys: set[str] = set()
    for item in revisions:
        if type(item) is not tuple or len(item) != 2:
            raise ValueError("Scope evidence must contain Run/revision pairs.")
        run_id, revision = item
        _identity(run_id)
        _revision(revision)
        if run_id in keys:
            raise ValueError("Scope evidence repeats a Run identity.")
        keys.add(run_id)


def _same_members(members: frozenset[str], revisions: tuple[tuple[str, int], ...]) -> bool:
    return members == frozenset(run_id for run_id, _ in revisions)


def _has_responsibilities(
    state: _State,
    members: frozenset[str],
    *,
    children: bool = True,
    reports: bool = True,
    queries: bool = True,
) -> bool:
    return (
        any(
            c.ticket.run_id in members and (reports or not c.reporting_only)
            for c in state.invocations.values()
        )
        or any(item.ticket.run_id in members for item in state.dispatches.values())
        or any(
            t.run_id in members and (queries or t.purpose != "query")
            for t in state.resource_uses.values()
        )
        or any(t.run_id in members for t in state.constructions.values())
        or any(t.invocation.ticket.run_id in members for t in state.controls.values())
        or children
        and any(
            state.runs[key].parent_id in members and not state.runs[key].terminal_committed
            for key in members
        )
    )


def _device_lease(state: _State, device_id: str, device: _Device) -> DeviceLease:
    generation = (
        state.runs[state.runs[device.run_id].root_id].generation
        if device.run_id is not None
        else None
    )
    return DeviceLease(
        device_id,
        device.run_id,
        generation,
        device.dispatch_epoch,
        device.fence_revision,
        device.ready,
        device.resource_ids,
        device.fenced,
        device.branch_run_id,
        tuple(sorted(device.fence_reasons)),
        device.fenced_operation,
        device.isolation_id
        if device.reconnect_sources or device.fence_reasons & {"operation", "anomaly", "explicit"}
        else None,
        device.current_release,
        device.recovery_dispatch,
    )


def _device_matches(state: _State, request: InvocationRequest) -> bool:
    if request.device_id is None:
        return True
    device = state.devices.get(request.device_id)
    return (
        device is not None
        and (
            not device.fenced
            or (
                device.recovery_dispatch is not None
                and device.recovery_dispatch.operation_id == request.operation_id
                and device.recovery_dispatch.source[0] == request.run_id
                and device.recovery_dispatch.revision == device.fence_revision
                and device.permits_response(device.recovery_dispatch.source)
            )
        )
        and device.run_id in _ancestor_ids(state, request.run_id)
        and (
            device.branch_run_id is None
            or device.branch_run_id in _ancestor_ids(state, request.run_id)
        )
        and device.dispatch_epoch == request.dispatch_epoch
    )


def _identity(value: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError("Identity must be a nonempty plain string.")


def _identities(values: tuple[str, ...]) -> None:
    if type(values) is not tuple:
        raise ValueError("Identity collection must be immutable.")
    for value in values:
        _identity(value)
    if len(set(values)) != len(values):
        raise ValueError("Identities must be unique.")


def _revision(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("Revision must be a nonnegative integer.")


def _validate_request(request: InvocationRequest) -> None:
    for value in (
        request.call_id,
        request.run_id,
        request.execution_id,
        request.activation_id,
        request.intent_commit_id,
    ):
        _identity(value)
    _identities(request.resource_ids)
    if request.kind not in {"invoke", "plan", "query", "read", "verification"}:
        raise ValueError("Unknown ordinary call kind.")
    _revision(request.source_revision)
    if request.kind == "verification" and request.device_id is not None:
        raise ValueError("Verification permission cannot dispatch a physical device action.")
    if request.delegation_ack and (
        request.kind != "invoke"
        or request.device_id is not None
        or request.operation_id is None
        or request.dispatch_token is None
        or request.blocks_hook_freeze
    ):
        raise ValueError("A delegation acknowledgement requires its original non-device dispatch.")
    if request.verification_target_run_id is not None:
        _identity(request.verification_target_run_id)
        if request.kind != "verification":
            raise ValueError("Only verification can carry a target Run.")
    if request.effect_verification and (
        request.kind != "verification" or request.verification_target_run_id is None
    ):
        raise ValueError("Effect verification requires its original target.")
    if request.operation_id is not None:
        _identity(request.operation_id)
    if (request.device_id is None) != (request.dispatch_epoch is None):
        raise ValueError("Device and dispatch epoch must be paired.")
    if request.device_id is not None:
        _identity(request.device_id)
        if type(request.dispatch_epoch) is not int or request.dispatch_epoch < 1:
            raise ValueError("Device dispatch epoch must be positive.")


def _validate_commit_outcome(outcome: CommitOutcome, revision: int | None) -> None:
    if outcome not in {"committed", "not_committed", "conflict", "unknown"}:
        raise ValueError("Unknown commit outcome.")
    if revision is not None:
        _revision(revision)
    if outcome == "committed" and revision is None:
        raise ValueError("Committed result requires a revision.")
    if outcome != "committed" and revision is not None:
        raise ValueError("Only confirmed commits publish a revision.")


def _control_snapshot(state: _State, run_id: str) -> ControlSnapshot:
    run = state.runs[run_id]
    ancestors = _ancestor_ids(state, run_id)
    members = _member_ids(state, run_id)
    calls = [c for c in state.invocations.values() if c.ticket.run_id in members]
    return ControlSnapshot(
        run_id=run_id,
        root_run_id=run.root_id,
        generation=state.runs[run.root_id].generation,
        blocked=_scope_blocked(state, run_id),
        recovery_blocked=any("recovery" in state.runs[item].cutoff_kinds for item in ancestors),
        closing=state.closing or any(state.runs[item].closing for item in ancestors),
        fenced_device_ids=tuple(
            key
            for key, device in state.devices.items()
            if device.fenced and device.run_id in members
        ),
        unflushed_local_guards=_unflushed_local_guards(state, members),
        input_guard_owners=((None,) if state.unflushed_local_guards else ())
        + tuple(sorted(key for key in members if state.runs[key].unflushed_local_guards)),
        invocation_owners=tuple((c.ticket.run_id, c.ticket.call_id) for c in calls),
        inflight_invocation_ids=tuple(
            c.ticket.call_id for c in calls if c.dispatched and not c.returned
        ),
        pending_control_owners=tuple(
            (t.invocation.ticket.run_id, t.control_id)
            for t in state.controls.values()
            if t.invocation.ticket.run_id in members
        ),
        construction_owners=tuple(
            (t.run_id, t.construction_id)
            for t in state.constructions.values()
            if t.run_id is not None and t.run_id in members
        ),
        dispatch_owners=tuple(
            (item.ticket.run_id, item.ticket.execution_id)
            for item in state.dispatches.values()
            if item.ticket.run_id in members
        ),
        terminal=run.terminal,
        terminal_committed=run.terminal_committed,
        cleanup_settled=run.cleanup_settled,
        ending_requested=run.ending_request is not None,
        execution_admitted=run.execution_admitted,
        effect_answer_token=state.runs[run.root_id].effect_answer_token,
        progression=run.progression,
        notification_tokens=tuple(
            t.token for t in state.notifications.values() if t.run_id == run_id
        ),
    )


def publish_control_wakes(callbacks: tuple[Callable[[], None], ...]) -> None:
    """Notify observers outside Control's lock."""
    for callback in callbacks:
        try:
            callback()
        except Exception as error:
            get_structured_logger(__name__).error(
                "Control progress listener failed.",
                extra=structured_log_extra(error_type=type(error).__name__),
            )
