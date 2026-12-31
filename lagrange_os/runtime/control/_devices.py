"""Device ownership, physical readiness and execution fences under the Runtime control lock."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from threading import Event, get_ident
from typing import TYPE_CHECKING, Literal

from lagrange_os.runtime.control._state import (
    AcceptanceTicket,
    ConstructionTicket,
    DeviceLease,
    InvocationTicket,
    PhysicalRevision,
    RecoveryDispatch,
    ResourceSnapshot,
    ResourceUseTicket,
    _ancestor_ids,
    _Device,
    _device_lease,
    _device_matches,
    _has_responsibilities,
    _identities,
    _identity,
    _member_ids,
    _revision,
    _same_members,
    _scope_blocked,
    _unflushed_local_guards,
    _validate_scope_evidence,
)
from lagrange_os.runtime.control.incoming import IsolationRelease, IsolationSource

if TYPE_CHECKING:
    from lagrange_os.runtime.control.controller import RuntimeControl

_DeviceScopeRejection = Literal[
    "device_not_registered", "owner_out_of_scope", "branch_out_of_scope"
]
_DeviceAvailabilityRejection = Literal[
    "device_not_ready", "device_fenced", "scope_blocked", "active_invocation"
]


class DeviceControl:
    """Device ownership, physical readiness and execution fences under the Runtime control lock."""

    def __init__(self, owner: RuntimeControl) -> None:
        self._owner = owner
        # Keep identities after native handoff so late registration cannot resurrect a handle.
        self._transport_ids: set[str] = set()
        # Immutable snapshot, installed at startup and after confirmed release commits.
        self.released_isolations: Mapping[str, object] = {}

    def claim_read_query(
        self,
        ticket: InvocationTicket,
        *,
        operation_id: str,
        device: DeviceLease,
        source_operation: tuple[str, str],
        concurrency: Literal["exclusive", "read_only"],
        use: ResourceUseTicket,
    ) -> bool:
        """Claim one retained-binding read after external admission, without motion or Stop.

        The original Tool stack and resource use remain responsible after this
        linearization point; a preceding cutoff or binding change refuses Submit.
        """
        with self._owner._lock:
            state = self._owner._state
            call = state.invocations.get(ticket.call_id)
            run = state.runs.get(ticket.run_id)
            current = state.devices.get(device.device_id)
            if (
                call is None
                or call.ticket != ticket
                or not call.dispatched
                or call.returned
                or call.sealed
                or call.reporting_only
                or call.read_query is not None
                or call.request.kind != "invoke"
                or call.request.operation_id != operation_id
                or call.request.device_id is not None
                or call.thread_id != get_ident()
                or run is None
                or ticket.generation != self._owner._generation(ticket.run_id)
                or self._owner.calls._invocation_blocked(call.request)
                or any(
                    state.runs[key].closing
                    or state.runs[key].ending_request is not None
                    or state.runs[key].terminal is not None
                    for key in _ancestor_ids(state, ticket.run_id)
                )
                or current is None
                or device.run_id != run.root_id
                or _device_lease(state, device.device_id, current) != device
                or use.run_id != ticket.run_id
                or use.purpose != "software"
                or use.resource_ids != device.resource_ids
                or state.resource_uses.get(use.token) != use
                or state.resource_use_threads.get(use.token) != get_ident()
            ):
                return False
            originals = self._owner.calls.device_query_invocations(
                source_operation[0], operation_id=source_operation[1]
            )
            if len(originals) != 1 or not (
                originals[0].dispatched
                and originals[0].request.device_id == device.device_id
                and originals[0].request.dispatch_epoch == device.dispatch_epoch
            ):
                return False
            for other in state.invocations.values():
                if not other.dispatched or other.returned:
                    continue
                if other.read_query is not None:
                    owner, mode = other.read_query
                    if owner == device.device_id and "exclusive" in (mode, concurrency):
                        return False
                elif other.request.device_id == device.device_id and concurrency == "exclusive":
                    return False
            call.read_query = (device.device_id, concurrency)
            return True

    def begin_effect_acceptance(
        self, root_run_id: str, *, generation: int
    ) -> AcceptanceTicket | None:
        """Order a historical observation against its original root, without device authority."""
        with self._owner._lock:
            root = self._owner._state.runs.get(root_run_id)
            if (
                root is None
                or root.root_id != root_run_id
                or root.generation != generation
                or root.closing
                or root.ending_request is not None
                or root.terminal is not None
                or self._owner._state.closing
            ):
                return None
            return self._owner.calls.begin_acceptance(root_run_id)

    def register_device(
        self,
        device_id: str,
        *,
        resource_ids: tuple[str, ...] = (),
        physical_clock: PhysicalRevision | None = None,
    ) -> DeviceLease:
        """Register physical identity before initialization; no Run owns it yet."""
        _identity(device_id)
        _identities(resource_ids)
        with self._owner._lock:
            if device_id in self._owner._state.devices:
                raise ValueError("Device identity is already registered.")
            if self._owner._state.closing:
                raise RuntimeError("Runtime device admission is sealed.")
            device = _Device(
                None,
                self._owner._state.device_epochs.get(device_id, 0),
                resource_ids=resource_ids,
                physical_clock=physical_clock,
            )
            self._owner._state.devices[device_id] = device
            return _device_lease(self._owner._state, device_id, device)

    def device_snapshots(self) -> tuple[DeviceLease, ...]:
        """Read the actual local device directory, without consulting provider state."""
        with self._owner._lock:
            return tuple(
                _device_lease(self._owner._state, key, device)
                for key, device in self._owner._state.devices.items()
            )

    def set_device_ready(
        self,
        device_id: str,
        ready: bool,
        *,
        physical_revision: int,
    ) -> DeviceLease:
        """Accept ordered physical evidence, independent of Run/dispatch generations.

        Publication happens outside the physical owner's lock. Its local version
        rejects delayed evidence; reconnecting never clears an existing fence.
        """
        if type(ready) is not bool:
            raise ValueError("Device readiness must be boolean.")
        if type(physical_revision) is not int or physical_revision < 0:
            raise ValueError("Physical revision must be a nonnegative integer.")
        with self._owner._lock:
            clock = self._owner._state.devices[device_id].physical_clock
        revoked, disconnect = clock.publication(physical_revision) if clock else (None, -1)
        with self._owner._lock:
            device = self._owner._state.devices[device_id]
            original = device.physical_readiness
            if original is not None:
                revision, original_ready = original
                if physical_revision < revision:
                    return _device_lease(self._owner._state, device_id, device)
                if physical_revision == revision:
                    if ready != original_ready:
                        raise ValueError("Physical revision has conflicting readiness.")
                    return _device_lease(self._owner._state, device_id, device)
            device.physical_readiness = (physical_revision, ready)
            device.physical_revoked = revoked
            device.ready = ready and not self._owner._state.closing
            self._owner._input_changed.notify_all()
            if not ready:
                disconnect = physical_revision
            if device.last_disconnect < disconnect <= physical_revision:
                device.last_disconnect = disconnect
                device.fence_reasons.add("disconnect")
                device.fence_revision += 1
                self._mark_recovery_activity(device)
            return _device_lease(self._owner._state, device_id, device)

    def attach_device_resources(
        self, device_id: str, *, resource_ids: tuple[str, ...]
    ) -> DeviceLease:
        """Associate transferred physical resources without changing any execution permission."""
        _identities(resource_ids)
        with self._owner._lock:
            device = self._owner._state.devices[device_id]
            if any(key not in self._owner._state.resources for key in resource_ids):
                raise ValueError("A device can only attach actually registered resources.")
            device.resource_ids = tuple(dict.fromkeys((*device.resource_ids, *resource_ids)))
            return _device_lease(self._owner._state, device_id, device)

    def register_transport(
        self, device_id: str, key: str, handle: object, construction: ConstructionTicket | None
    ) -> None:
        """Attach the original opaque transport and its actual factory in one Control decision."""
        with self._owner._lock:
            state = self._owner._state
            device = state.devices[device_id]
            if (
                construction is not None
                and state.constructions.get(construction.construction_id) != construction
            ):
                construction = None
            resource = state.resources.get(key)
            if resource is None:
                if key in self._transport_ids:
                    raise RuntimeError("Transport admission is sealed after cleanup handoff.")
                if construction is not None:
                    self._owner.resources.register_construction_resource(
                        construction, key, handle=handle
                    )
                else:
                    self._owner.resources.register_resource(key, handle=handle)
                self._transport_ids.add(key)
            elif key not in self._transport_ids or resource.handle is not handle:
                raise ValueError("Transport resource identity conflicts.")
            elif construction is not None:
                self._owner.resources.use_construction_resources(construction, (key,))
            if key not in device.resource_ids:
                device.resource_ids += (key,)
            if construction is None and state.resources[key].sealed:
                raise RuntimeError(
                    "Transport admission is sealed; the transferred handle remains owned."
                )

    def transport_snapshots(self) -> tuple[ResourceSnapshot, ...]:
        """Read registered transport handles while Control still holds their cleanup duty."""
        with self._owner._lock:
            return tuple(
                item
                for item in self._owner.resources.snapshot()
                if item.resource_id in self._transport_ids
            )

    def claim_device_branch(
        self, device_ids: tuple[str, ...], run_id: str
    ) -> tuple[DeviceLease, ...] | None:
        """Reserve root-selected devices atomically for one top-level child branch."""
        _identities(device_ids)
        with self._owner._lock:
            if _scope_blocked(self._owner._state, run_id):
                return None
            ancestors = _ancestor_ids(self._owner._state, run_id)
            if len(ancestors) < 2:
                raise ValueError("A branch claim requires a child Run.")
            root_id, branch_id = ancestors[-1], ancestors[-2]
            devices = tuple(self._owner._state.devices[key] for key in device_ids)
            if any(
                not device.ready
                or device.fenced
                or device.run_id not in {None, root_id}
                or device.branch_run_id not in {None, branch_id}
                for device in devices
            ):
                return None
            if any(
                call.request.device_id in device_ids
                and branch_id not in _ancestor_ids(self._owner._state, call.ticket.run_id)
                for call in self._owner._state.invocations.values()
            ):
                return None
            for device_id, device in zip(device_ids, devices):
                if device.run_id is None:
                    device.run_id = root_id
                    device.dispatch_epoch += 1
                    self._owner._state.device_epochs[device_id] = device.dispatch_epoch
                device.branch_run_id = branch_id
            return tuple(
                _device_lease(self._owner._state, key, device)
                for key, device in zip(device_ids, devices)
            )

    def release_device_branch(
        self,
        run_id: str,
        *,
        generation: int,
        source_revisions: tuple[tuple[str, int], ...],
    ) -> bool:
        """Return a terminal top-level branch's claims after its real original users exit."""
        _validate_scope_evidence(source_revisions)
        with self._owner._lock:
            run = self._owner._run(run_id)
            if run.parent_id != run.root_id:
                return True
            branch = _member_ids(self._owner._state, run_id)
            if generation != self._owner._generation(run_id) or not run.terminal_committed:
                return False
            if not _same_members(branch, source_revisions):
                return False
            if _unflushed_local_guards(self._owner._state, branch) or _has_responsibilities(
                self._owner._state, branch, queries=False
            ):
                return False
            if any(use.run_id in branch for use in self._owner._state.resource_uses.values()):
                run.query_exit_waiting = True
                return False
            run.query_exit_waiting = False
            for device in self._owner._state.devices.values():
                if device.branch_run_id == run_id:
                    device.branch_run_id = None
            return True

    def claim_device(self, device_id: str, run_id: str) -> DeviceLease | None:
        """Claim a free device for an original Run and advance its dispatch epoch."""
        _identity(device_id)
        with self._owner._lock:
            if _scope_blocked(self._owner._state, run_id):
                return None
            existing = self._owner._state.devices[device_id]
            if not existing.ready or existing.fenced or existing.run_id not in {None, run_id}:
                return None
            if existing.run_id == run_id:
                return _device_lease(self._owner._state, device_id, existing)
            epoch = self._owner._state.device_epochs.get(device_id, 0) + 1
            self._owner._state.device_epochs[device_id] = epoch
            existing.run_id = run_id
            existing.dispatch_epoch = epoch
            return _device_lease(self._owner._state, device_id, existing)

    def fence_device(
        self,
        device_id: str,
        *,
        reason: Literal["explicit", "anomaly", "operation"] = "explicit",
        operation: tuple[str, str] | None = None,
    ) -> DeviceLease:
        """Install a new fence revision; an old release token cannot clear it."""
        with self._owner._lock:
            device = self._owner._state.devices[device_id]
            if reason == "operation":
                # A new execution cannot inherit the previous operation's release proof.
                device.fenced_operation = operation
            device.fence_reasons.add(reason)
            device.isolation_id = str(self._owner._next())
            device.fence_revision += 1
            self._mark_recovery_activity(device)
            self._owner._input_changed.notify_all()
            return _device_lease(self._owner._state, device_id, device)

    def fence_device_for_run(self, device_id: str, run_id: str) -> DeviceLease | None:
        """Fence only while this original Run still owns active root/branch authority."""
        with self._owner._lock:
            if _scope_blocked(self._owner._state, run_id) or not self.device_in_scope(
                device_id, run_id
            ):
                return None
            # Only the first fence on the current dispatch belongs to its invocation.
            # A later fence is independent and needs its own release.
            state = self._owner._state
            if "operation" not in state.devices[device_id].fence_reasons:
                generation = self._owner._generation(run_id)
                for call in state.invocations.values():
                    request = call.request
                    if (
                        call.dispatched
                        and call.ticket.run_id == run_id
                        and call.ticket.generation == generation
                        and request.kind == "invoke"
                        and request.device_id == device_id
                        and request.operation_id is not None
                        and _device_matches(state, request)
                    ):
                        return self.fence_device(
                            device_id, reason="operation", operation=(run_id, request.operation_id)
                        )
            return self.fence_device(device_id)

    def device_snapshot(self, device_id: str) -> DeviceLease | None:
        """Read current local owner and epoch without exporting mutable device state."""
        with self._owner._lock:
            device = self._owner._state.devices.get(device_id)
            return None if device is None else _device_lease(self._owner._state, device_id, device)

    def device_in_scope(self, device_id: str, run_id: str) -> bool:
        """Read root/branch membership for views, without implying availability or permission."""
        return self.device_scope_rejection(device_id, run_id) is None

    def device_scope_rejection(self, device_id: str, run_id: str) -> _DeviceScopeRejection | None:
        """Return the first rejecting membership predicate from one Control snapshot."""
        with self._owner._lock:
            device = self._owner._state.devices.get(device_id)
            ancestors = _ancestor_ids(self._owner._state, run_id)
            if device is None:
                return "device_not_registered"
            if device.run_id not in ancestors:
                return "owner_out_of_scope"
            if device.branch_run_id is not None and device.branch_run_id not in ancestors:
                return "branch_out_of_scope"
            return None

    def device_available_to(self, device_id: str, run_id: str) -> bool:
        """Read local readiness and current authority; actual dispatch still requires an
        atomic claim.
        """
        return self.device_availability_rejection(device_id, run_id) is None

    def device_availability_rejection(
        self, device_id: str, run_id: str
    ) -> _DeviceScopeRejection | _DeviceAvailabilityRejection | None:
        """Inspect the actual availability predicates atomically without claiming dispatch."""
        with self._owner._lock:
            device = self._owner._state.devices.get(device_id)
            if device is None:
                return "device_not_registered"
            rejection = self.device_scope_rejection(device_id, run_id)
            if rejection is not None:
                return rejection
            if not device.ready:
                return "device_not_ready"
            if device.fenced:
                return "device_fenced"
            if _scope_blocked(self._owner._state, run_id):
                return "scope_blocked"
            if any(
                call.request.device_id == device_id
                and (
                    not call.reporting_only or call.request.dispatch_epoch == device.dispatch_epoch
                )
                for call in self._owner._state.invocations.values()
            ):
                return "active_invocation"
            return None

    def next_device_dispatch(
        self, lease: DeviceLease, *, run_id: str, recovery: RecoveryDispatch | None = None
    ) -> DeviceLease | None:
        """Advance a retained owner's epoch only after its previous use has settled."""
        with self._owner._lock:
            device = self._owner._state.devices.get(lease.device_id)
            if (
                device is None
                or _device_lease(self._owner._state, lease.device_id, device) != lease
            ):
                return None
            ancestors = _ancestor_ids(self._owner._state, run_id)
            if recovery is not None and (
                recovery.source[0] != run_id
                or recovery.epoch != lease.dispatch_epoch
                or recovery.revision != lease.fence_revision
                or device.recovery_dispatch is not None
            ):
                return None
            if (
                lease.run_id not in ancestors
                or not device.ready
                or (
                    device.fenced
                    and (recovery is None or not device.permits_response(recovery.source))
                )
                or _scope_blocked(self._owner._state, run_id)
                or device.branch_run_id is not None
                and device.branch_run_id not in ancestors
            ):
                return None
            if any(
                c.request.device_id == lease.device_id
                and (not c.reporting_only or c.request.dispatch_epoch == lease.dispatch_epoch)
                and not (recovery is not None and recovery.follows(c))
                for c in self._owner._state.invocations.values()
            ):
                return None
            device.recovery_dispatch = recovery if device.fenced else None
            device.dispatch_epoch += 1
            device.query_invocations = ()
            self._owner._state.device_epochs[lease.device_id] = device.dispatch_epoch
            return _device_lease(self._owner._state, lease.device_id, device)

    def release_device_fence(
        self,
        lease: DeviceLease,
        *,
        source_revisions: tuple[tuple[str, int], ...],
        runtime_revision: int,
        proven_only: bool = False,
        expected_generation: int | None = None,
    ) -> bool:
        """Unfence the original lease after settlement in the expected live generation."""
        _validate_scope_evidence(source_revisions)
        _revision(runtime_revision)
        with self._owner._lock:
            if expected_generation is not None and (
                lease.run_id is None
                or self._owner._generation(lease.run_id) != expected_generation
                or self._owner._scope_closing(lease.run_id)
            ):
                return False
            if (
                (lease.fenced_operation is not None and not proven_only)
                or not self._device_release_ready(lease, source_revisions)
                or _scope_blocked(self._owner._state, lease.run_id)
            ):
                return False
            device = self._owner._state.devices[lease.device_id]
            if lease.isolation_id is None and lease.fenced_operation is not None:
                self._release_expired_dispatch(device, lease)
            device.fence_reasons.difference_update(("anomaly", "operation", "scope"))
            device.isolated_anomalies.clear()
            device.fenced_operation = None
            device.recovery_dispatch = None
            if not proven_only:
                device.fence_reasons.discard("explicit")
            return not device.fenced

    def release_device(
        self,
        lease: DeviceLease,
        *,
        source_revisions: tuple[tuple[str, int], ...],
        ended_operation: tuple[str, str] | None = None,
    ) -> bool:
        """Return usage and retire only the guarded original execution in one lock."""
        _validate_scope_evidence(source_revisions)
        with self._owner._lock:
            if not self._device_release_ready(lease, source_revisions):
                return False
            device = self._owner._state.devices[lease.device_id]
            if ended_operation is not None:
                if (
                    ended_operation != lease.fenced_operation
                    or ended_operation[0] not in dict(source_revisions)
                    or lease.run_id is None
                    or not self._owner._scope_closing(lease.run_id)
                ):
                    return False
                device.fence_reasons.discard("operation")
                device.fenced_operation = None
                device.recovery_dispatch = None
            device.run_id = None
            device.branch_run_id = None
            device.query_invocations = ()
            return True

    def release_unbound_device_fence(
        self,
        lease: DeviceLease,
        *,
        runtime_revision: int,
        release_reasons: tuple[str, ...] = ("explicit", "anomaly", "scope"),
        ended_operation: tuple[str, str] | None = None,
    ) -> bool:
        """Unfence an unowned identity only against current confirmed Runtime evidence."""
        _revision(runtime_revision)
        with self._owner._lock:
            device = self._owner._state.devices.get(lease.device_id)
            if (
                device is None
                or device.run_id is not None
                or _device_lease(self._owner._state, lease.device_id, device) != lease
            ):
                return False
            if self._owner._state.closing:
                return False
            if (
                _unflushed_local_guards(self._owner._state, frozenset(self._owner._state.runs))
                or self._owner._ingress_backpressure
            ):
                return False
            proven_users = {
                token
                for token, original in self._owner.abandoned.abandoned_invocations.items()
                if original.request.device_id == lease.device_id
            }
            if any(
                self._owner._state.resources[key].users - proven_users
                for key in device.resource_ids
            ):
                return False
            if ended_operation is not None:
                if ended_operation != lease.fenced_operation or self._device_in_use(
                    lease, releasing=False
                ):
                    return False
                device.fence_reasons.discard("operation")
                device.fenced_operation = None
                device.recovery_dispatch = None
            if "anomaly" in release_reasons:
                device.isolated_anomalies.clear()
            # Only the original connection may complete a disconnect review.
            device.fence_reasons.difference_update(
                set(release_reasons) & {"scope", "anomaly", "explicit"}
            )
            return not device.fenced

    def record_reconnect_isolation(
        self, lease: DeviceLease, sources: frozenset[IsolationSource]
    ) -> bool:
        """Expose original reuse blockers found by the current reconnect check."""
        with self._owner._lock:
            state = self._owner._state
            device = state.devices.get(lease.device_id)
            if (
                state.closing
                or device is None
                or lease.fence_reasons != ("disconnect",)
                or device.reconnect_sources == sources
                or _device_lease(state, lease.device_id, device) != lease
            ):
                return False
            device.reconnect_sources = sources
            device.isolation_id = str(self._owner._next()) if sources else None
            return True

    def can_recheck_disconnect(self, lease: DeviceLease, physical_revision: int) -> bool:
        """Require the same idle lease before and after local storage reads."""
        with self._owner._lock:
            state = self._owner._state
            device = state.devices[lease.device_id]
            return (
                lease.fence_reasons == ("disconnect",)
                and lease.fenced_operation is None
                and lease.ready
                and _device_lease(state, lease.device_id, device) == lease
                and device.physical_readiness == (physical_revision, True)
                and device.physical_revoked is not None
                and not device.physical_revoked.is_set()
                and not state.closing
                and not state.blocked
                and not self._owner._ingress_backpressure
                and not self._reconnect_has_responsibilities(lease)
            )

    def confirm_reconnect(
        self,
        lease: DeviceLease,
        physical_revision: int,
        members: tuple[str, ...],
        session_current: Callable[[], bool],
    ) -> bool:
        """Release only the exact disconnect with current evidence under one lock."""
        with self._owner._lock:
            device = self._owner._state.devices[lease.device_id]
            if (
                not self.can_recheck_disconnect(lease, physical_revision)
                or self._owner.current_run_ids() != members
                or device.physical_revoked is None
                or not session_current()
                or device.physical_revoked.is_set()
            ):
                return False
            device.fence_reasons.remove("disconnect")
            device.reconnect_sources = frozenset()
            device.isolation_id = None
            self._owner._input_changed.notify_all()
            return True

    def _reconnect_has_responsibilities(self, lease: DeviceLease) -> bool:
        """A known peer can keep using its own binding on the same transport."""
        state = self._owner._state
        shared_users: dict[str, set[int]] = {}
        for call in state.invocations.values():
            peer = call.request.device_id
            if peer == lease.device_id:
                if call.reporting_only and call.request.dispatch_epoch != lease.dispatch_epoch:
                    continue
                return True
            if peer is not None and call.dispatched and peer in state.devices:
                for key in state.devices[peer].resource_ids:
                    shared_users.setdefault(key, set()).add(call.ticket.token)
        if _unflushed_local_guards(state, frozenset(state.runs)):
            return True
        return any(
            state.resources[key].sealed or state.resources[key].users - shared_users.get(key, set())
            for key in lease.resource_ids
        )

    def _device_release_ready(
        self, lease: DeviceLease, source_revisions: tuple[tuple[str, int], ...]
    ) -> bool:
        device = self._owner._state.devices.get(lease.device_id)
        if (
            lease.run_id is None
            or device is None
            or _device_lease(self._owner._state, lease.device_id, device) != lease
        ):
            return False
        members = _member_ids(self._owner._state, self._owner._run(lease.run_id).root_id)
        return (
            (
                device.branch_run_id is None
                or self._owner._run(device.branch_run_id).terminal_committed
            )
            and _same_members(members, source_revisions)
            and not _unflushed_local_guards(self._owner._state, members)
            and not self._device_in_use(
                lease, releasing=lease.isolation_id is None and lease.fenced_operation is not None
            )
        )

    def _fence_members(self, members: frozenset[str], *, include_unowned: bool = False) -> None:
        for device in self._owner._state.devices.values():
            if (
                device.run_id in members or include_unowned
            ) and "scope" not in device.fence_reasons:
                device.fence_reasons.add("scope")
                if device.isolation_id is not None:
                    device.isolation_id = str(self._owner._next())
                device.fence_revision += 1
                self._mark_recovery_activity(device)

    def isolation_sources(
        self, device_id: str, isolation_id: str
    ) -> tuple[DeviceLease, tuple[IsolationSource, ...]] | None:
        """Capture only the requested software causes. A disconnect has no release identity."""
        if not isolation_id:
            return None
        with self._owner._lock:
            state = self._owner._state
            device = state.devices.get(device_id)
            if state.closing or device is None:
                return None
            lease = _device_lease(state, device_id, device)
            if lease.isolation_id != isolation_id:
                return None
            return lease, (*device.isolated_anomalies.values(), *device.reconnect_sources)

    def record_isolation_release(self, lease: DeviceLease, decision: IsolationRelease) -> bool:
        """Retain the original scope across a new fault, never across a new dispatch."""
        with self._owner._lock:
            state = self._owner._state
            device = state.devices.get(lease.device_id)
            if (
                state.closing
                or not device
                or device.dispatch_epoch != lease.dispatch_epoch
                or device.current_release != lease.isolation_release
                or not _device_lease(state, lease.device_id, device).isolation_id
            ):
                return False
            device.isolation_release = decision
            return True

    def release_isolation(
        self, lease: DeviceLease, isolation_id: str, *, released: Mapping[str, object]
    ) -> bool:
        """Revoke only an expired single-device dispatch and retain actual physical duties."""
        with self._owner._lock:
            state = self._owner._state
            device = state.devices.get(lease.device_id)
            self.released_isolations = released
            if state.closing or device is None or not lease.isolation_id:
                return False
            current = _device_lease(state, lease.device_id, device)
            if current.dispatch_epoch != lease.dispatch_epoch:
                return False
            if device.isolation_release and device.isolation_release.isolation_id == isolation_id:
                device.isolation_release = None
            # A heartbeat can advance a source during the write without changing
            # the lease. Keep exactly the observations this receipt did not cover.
            device.isolated_anomalies = {
                key: source
                for key, source in device.isolated_anomalies.items()
                if source.key not in released
            }
            if (
                current.isolation_id != isolation_id
                or current.fenced_operation != lease.fenced_operation
            ):
                # Retire only the exact source keys. The newer fence keeps its
                # identity, its owner, and all independent obligations.
                return False
            device.isolation_id = str(self._owner._next()) if device.isolated_anomalies else None
            device.reconnect_sources = frozenset()
            device.fence_reasons.discard("explicit")
            if not device.isolated_anomalies:
                device.fence_reasons.discard("anomaly")
            self._release_expired_dispatch(device, current)
            device.fence_reasons.discard("operation")
            device.fenced_operation = None
            device.recovery_dispatch = None
            device.fence_revision += 1
            self._owner._input_changed.notify_all()
            return True

    def _device_in_use(self, lease: DeviceLease, *, releasing: bool) -> bool:
        return any(
            (
                not call.reporting_only
                or not releasing
                and call.request.dispatch_epoch == lease.dispatch_epoch
            )
            and (
                call.request.device_id == lease.device_id
                or call.read_query is not None
                and call.read_query[0] == lease.device_id
            )
            for call in self._owner._state.invocations.values()
        )

    def _release_expired_dispatch(self, device: _Device, lease: DeviceLease) -> None:
        state = self._owner._state
        owner = state.runs.get(lease.run_id) if lease.run_id is not None else None
        if owner is not None and not owner.terminal_committed and lease.fenced_operation is None:
            return
        device.fence_reasons.discard("scope")
        device.run_id = None
        device.branch_run_id = None
        device.query_invocations = ()
        if lease.run_id is not None or lease.fenced_operation is not None:
            device.dispatch_epoch += 1
            state.device_epochs[lease.device_id] = device.dispatch_epoch

    def force_clear_fences(
        self, device_id: str, *, reason: str
    ) -> tuple[tuple[str, ...], DeviceLease]:
        """Clear operator-acknowledged stuck fences on one registered device."""
        _identity(device_id)
        _identity(reason)
        with self._owner._lock:
            if self._owner._state.closing:
                raise RuntimeError("Runtime device admission is sealed.")
            clock = self._owner._state.devices[device_id].physical_clock
        publication = clock.current_publication() if clock is not None else None
        with self._owner._lock:
            state = self._owner._state
            if state.closing:
                raise RuntimeError("Runtime device admission is sealed.")
            device = state.devices[device_id]
            cleared = self._clear_device_fences_locked(device, publication)
            if not cleared:
                return cleared, _device_lease(state, device_id, device)
            self._owner.abandoned.degraded(
                self._owner.runtime_id,
                "operator_force_clear_device_fences",
                device_id,
                reason,
            )
            self._owner._input_changed.notify_all()
            return cleared, _device_lease(state, device_id, device)

    def _clear_device_fences_locked(
        self, device: _Device, publication: tuple[int, Event, int] | None
    ) -> tuple[str, ...]:
        removable = {"disconnect", "operation", "explicit", "anomaly"}
        if device.run_id is None or device.run_id not in self._owner._state.runs:
            removable.add("scope")
        cleared = tuple(sorted(device.fence_reasons & removable))
        if not cleared:
            return ()
        device.isolated_anomalies.clear()
        device.isolation_id = None
        device.reconnect_sources = frozenset()
        device.fence_reasons.difference_update(removable)
        device.fenced_operation = None
        device.recovery_dispatch = None
        if (
            publication is not None
            and device.ready
            and (device.physical_revoked is None or device.physical_revoked.is_set())
        ):
            current_rev, current_revoked, current_disconnect = publication
            if device.physical_readiness is None or current_rev >= device.physical_readiness[0]:
                device.physical_readiness = (current_rev, True)
                device.physical_revoked = current_revoked
                device.last_disconnect = max(device.last_disconnect, current_disconnect)
        device.fence_revision += 1
        return cleared

    def _force_release_members_locked(self, members: frozenset[str]) -> tuple[str, ...]:
        """Release device leases and root-bound fences held by a force-released root tree."""
        state = self._owner._state
        old = {key for key, item in self._owner._anomalies.items() if item.run_id in members}
        released: list[str] = []
        for device_id, device in state.devices.items():
            owned = device.run_id in members or device.branch_run_id in members
            fenced_by_member = (
                device.fenced_operation is not None and device.fenced_operation[0] in members
            )
            stale = old.intersection(device.isolated_anomalies)
            if not (owned or fenced_by_member or stale):
                continue
            released.append(device_id)
            for key in stale:
                del device.isolated_anomalies[key]
            if stale and not device.isolated_anomalies:
                device.fence_reasons.discard("anomaly")
            if fenced_by_member:
                device.fenced_operation = None
                device.recovery_dispatch = None
                device.fence_reasons.discard("operation")
            if owned or (fenced_by_member and device.run_id is None):
                device.run_id = None
                device.branch_run_id = None
                device.query_invocations = ()
                device.fence_reasons.difference_update(("scope", "operation"))
                device.dispatch_epoch += 1
                state.device_epochs[device_id] = device.dispatch_epoch
            if device.fence_reasons <= {"disconnect"}:
                device.isolation_id = None
                device.reconnect_sources = frozenset()
            device.fence_revision += 1
        return tuple(released)

    def _mark_recovery_activity(self, device: _Device) -> None:
        if device.run_id is not None and device.run_id in self._owner._state.runs:
            root_id = self._owner._run(device.run_id).root_id
            self._owner._run(root_id).recovery_activity = True
