"""Factory reservations, real resource users and unique close attempts under the Runtime
control lock.
"""

from __future__ import annotations

from threading import get_ident
from typing import TYPE_CHECKING, Literal

from lagrange_os.common.time import now_iso
from lagrange_os.runtime.control._state import (
    ConstructionResult,
    ConstructionSnapshot,
    ConstructionTicket,
    ResourceCloseTicket,
    ResourceSnapshot,
    ResourceUseTicket,
    _ancestor_ids,
    _execution_blocked,
    _identities,
    _identity,
    _is_descendant,
    _Resource,
)
from lagrange_os.runtime.control.errors import ResourceUseSealed
from lagrange_os.runtime.control.incoming import ControlBudget

if TYPE_CHECKING:
    from lagrange_os.runtime.control.controller import RuntimeControl


class ResourceControl:
    """Factory reservations, real resource users and unique close attempts under the Runtime
    control lock.
    """

    def __init__(self, owner: RuntimeControl) -> None:
        self._owner = owner

    def reserve_construction(
        self,
        construction_id: str,
        *,
        run_id: str | None = None,
        resource_ids: tuple[str, ...] = (),
    ) -> ConstructionTicket:
        """Own a factory before invoking it; retry returns the original reservation."""
        _identity(construction_id)
        _identities(resource_ids)
        with self._owner._lock:
            existing = self._owner._state.constructions.get(
                construction_id
            ) or self._owner._state.finished_constructions.get(construction_id)
            if existing is not None:
                if existing.run_id != run_id or existing.resource_ids != resource_ids:
                    raise ValueError("Construction identity conflicts.")
                return existing
            if _execution_blocked(self._owner._state, run_id):
                raise RuntimeError("Construction admission is sealed.")
            if len(self._owner._state.constructions) >= self._owner._acceptance_limit:
                raise BufferError("Construction capacity exhausted.")
            resources = self._usable_resources(resource_ids, run_id)
            ticket = ConstructionTicket(
                construction_id,
                run_id,
                self._owner._generation(run_id) if run_id is not None else None,
                self._owner._next(),
                resource_ids,
            )
            self._owner._state.constructions[construction_id] = ticket
            self._owner._state.construction_resources[ticket.token] = {}
            self._owner._state.construction_borrowed[ticket.token] = set()
            for resource in resources:
                resource.users.add(ticket.token)
            return ticket

    def start_construction(self, ticket: ConstructionTicket) -> bool:
        """Claim the real factory thread at entry; submission does not count as execution."""
        thread_id = get_ident()
        with self._owner._lock:
            if self._owner._state.constructions.get(ticket.construction_id) != ticket:
                return False
            if ticket.token in self._owner._state.construction_threads:
                return False
            if not self._construction_publishable(ticket):
                return False
            self._owner._state.construction_threads[ticket.token] = thread_id
            return True

    def register_construction_resource(
        self, ticket: ConstructionTicket, resource_id: str, *, handle: object = None
    ) -> None:
        """Transfer a real resource and its factory user atomically, including after cutoff.

        Handles are opaque immutable references supplied by the owner; control
        never invokes, copies, formats or compares their user-defined methods.
        """
        _identity(resource_id)
        with self._owner._lock:
            if self._owner._state.constructions.get(ticket.construction_id) != ticket:
                raise ValueError("Unknown construction reservation.")
            if ticket.token not in self._owner._state.construction_threads:
                raise RuntimeError("Factory has not entered actual execution.")
            if resource_id in self._owner._state.resources:
                raise ValueError("Resource already registered.")
            self._owner._state.resources[resource_id] = _Resource(
                ticket.run_id,
                users={ticket.token},
                sealed=not self._construction_publishable(ticket),
                handle=handle,
            )
            self._owner._state.construction_resources[ticket.token][resource_id] = None

    def claim_factory_publish(self, ticket: ConstructionTicket) -> bool:
        """Check publication at the original factory boundary without releasing its users."""
        with self._owner._lock:
            return (
                self._owner._state.constructions.get(ticket.construction_id) == ticket
                and ticket.token in self._owner._state.construction_threads
                and self._construction_publishable(ticket)
            )

    def use_construction_resources(
        self, ticket: ConstructionTicket, resource_ids: tuple[str, ...]
    ) -> None:
        """Retain an actual factory's shared resource before using the transferred handle."""
        _identities(resource_ids)
        with self._owner._lock:
            if (
                self._owner._state.constructions.get(ticket.construction_id) != ticket
                or ticket.token not in self._owner._state.construction_threads
            ):
                raise ValueError("Only an actual original factory can attach resource users.")
            resources = tuple(self._owner._state.resources[key] for key in resource_ids)
            if any(resource.closed or resource.close_ticket is not None for resource in resources):
                raise RuntimeError("A closing resource cannot acquire a late factory user.")
            ancestors = (
                _ancestor_ids(self._owner._state, ticket.run_id)
                if ticket.run_id is not None
                else ()
            )
            if any(
                resource.run_id is not None and resource.run_id not in ancestors
                for resource in resources
            ):
                raise ValueError("Construction resource belongs to another scope.")
            for key, resource in zip(resource_ids, resources):
                resource.users.add(ticket.token)
                self._owner._state.construction_borrowed[ticket.token].add(key)

    def constructions(self) -> tuple[ConstructionSnapshot, ...]:
        """Read actual pending factories and their original registered resources."""
        with self._owner._lock:
            return tuple(
                ConstructionSnapshot(
                    ticket,
                    self._owner._state.construction_threads.get(ticket.token),
                    tuple(self._owner._state.construction_resources[ticket.token]),
                )
                for ticket in self._owner._state.constructions.values()
            )

    def finish_construction(
        self, ticket: ConstructionTicket, *, resource_ids: tuple[str, ...] = ()
    ) -> ConstructionResult:
        """Register returned resources atomically; stale permission only allows cleanup."""
        _identities(resource_ids)
        with self._owner._lock:
            previous = self._owner._state.construction_results.get(ticket.token)
            if previous is not None:
                if resource_ids and previous.resource_ids != resource_ids:
                    raise ValueError("Construction result conflicts.")
                return previous
            if self._owner._state.constructions.get(ticket.construction_id) != ticket:
                raise ValueError("Unknown construction reservation.")
            thread_id = self._owner._state.construction_threads.get(ticket.token)
            if thread_id is not None and thread_id != get_ident():
                raise RuntimeError("Only the actual factory thread may finish construction.")
            if any(key in self._owner._state.resources for key in resource_ids):
                raise ValueError("Resource already registered.")
            publish = self._construction_publishable(ticket)
            transferred = self._owner._state.construction_resources[ticket.token]
            for resource_id in resource_ids:
                self._owner._state.resources[resource_id] = _Resource(
                    ticket.run_id, sealed=not publish
                )
                transferred[resource_id] = None
            for resource_id in (
                *ticket.resource_ids,
                *transferred,
                *self._owner._state.construction_borrowed[ticket.token],
            ):
                self._owner._state.resources[resource_id].users.discard(ticket.token)
            for resource_id in transferred:
                if not publish:
                    self._owner._state.resources[resource_id].sealed = True
            del self._owner._state.constructions[ticket.construction_id]
            self._owner._state.construction_threads.pop(ticket.token, None)
            result = ConstructionResult(publish, tuple(transferred))
            del self._owner._state.construction_resources[ticket.token]
            del self._owner._state.construction_borrowed[ticket.token]
            self._owner._state.construction_results[ticket.token] = result
            self._owner._state.finished_constructions[ticket.construction_id] = ticket
            return result

    def register_resource(
        self,
        resource_id: str,
        *,
        run_id: str | None = None,
        handle: object = None,
        control_resource: bool = False,
    ) -> None:
        """Admit owned resources before their scope settles; factories use reservations."""
        _identity(resource_id)
        with self._owner._lock:
            if run_id is not None:
                # A deadline projection can lose its scope to confirmed retirement.
                if control_resource and run_id not in self._owner._state.runs:
                    raise ResourceUseSealed((resource_id,))
                run = self._owner._run(run_id)
                if run.cleanup_settled or (control_resource and run.force_releasing):
                    raise ResourceUseSealed((resource_id,))
            elif control_resource and self._owner._state.anomaly_ingress_sealed:
                # Final Runtime handoff keeps its existing budget, but no new
                # source can create a deadline projection after this atomic seal.
                raise ResourceUseSealed((resource_id,))
            if resource_id in self._owner._state.resources:
                raise ValueError("Resource already registered.")
            self._owner._state.resources[resource_id] = _Resource(
                run_id,
                sealed=not control_resource and _execution_blocked(self._owner._state, run_id),
                handle=handle,
            )

    def acquire_resources(
        self,
        resource_ids: tuple[str, ...],
        *,
        run_id: str | None = None,
    ) -> ResourceUseTicket:
        """Own non-dispatch I/O before calling it; this is not a query-exit permission."""
        return self._acquire_resources(resource_ids, run_id=run_id, purpose="use")

    def acquire_software_resources(
        self, resource_ids: tuple[str, ...], *, run_id: str
    ) -> ResourceUseTicket:
        """Track the actual provider stack separately from physical use and storage queries."""
        with self._owner._lock:
            if run_id not in self._owner._state.runs or self._owner.abandoned.expired(run_id):
                raise ResourceUseSealed(resource_ids)
            return self._acquire_resources(resource_ids, run_id=run_id, purpose="software")

    def acquire_registered_resource(
        self, resource_id: str, *, handle: object
    ) -> ResourceUseTicket | None:
        """Own the exact registered handle or return None once it is replaced or sealed."""
        _identity(resource_id)
        with self._owner._lock:
            resource = self._owner._state.resources.get(resource_id)
            if (
                resource is None
                or resource.handle is not handle
                or resource.sealed
                or (
                    resource.run_id is not None
                    and self._owner._run(resource.run_id).force_releasing
                )
                or resource.closed
            ):
                return None
            return self._acquire_resources((resource_id,), run_id=resource.run_id, purpose="use")

    def _acquire_resources(
        self,
        resource_ids: tuple[str, ...],
        *,
        run_id: str | None,
        purpose: Literal["use", "query", "software"],
    ) -> ResourceUseTicket:
        _identities(resource_ids)
        with self._owner._lock:
            if run_id is not None:
                self._owner._run(run_id)
            if len(self._owner._state.resource_uses) >= self._owner._acceptance_limit:
                raise BufferError("Resource use capacity exhausted.")
            resources = self._usable_resources(resource_ids, run_id)
            ticket = ResourceUseTicket(resource_ids, run_id, self._owner._next(), purpose)
            self._owner._state.resource_uses[ticket.token] = ticket
            self._owner._state.resource_use_threads[ticket.token] = get_ident()
            for resource in resources:
                resource.users.add(ticket.token)
            return ticket

    def finish_resource_io(self, ticket: ResourceUseTicket) -> bool:
        """End actual I/O while retaining the original unresolved dependency on its resources."""
        with self._owner._lock:
            if self._owner._state.resource_uses.get(ticket.token) != ticket:
                return False
            thread_id = self._owner._state.resource_use_threads.get(ticket.token)
            if thread_id is None:
                return False
            if thread_id != get_ident():
                raise ValueError("Only the actual resource user can finish its I/O.")
            del self._owner._state.resource_use_threads[ticket.token]
            return True

    def release_resources(self, ticket: ResourceUseTicket) -> bool:
        """Release only the original use after actual return and retained responsibility
        resolution.
        """
        with self._owner._lock:
            if self._owner._state.resource_uses.get(ticket.token) == ticket:
                for resource_id in ticket.resource_ids:
                    self._owner._state.resources[resource_id].users.discard(ticket.token)
                del self._owner._state.resource_uses[ticket.token]
                self._owner._state.resource_use_threads.pop(ticket.token, None)
                return True
            detached = self._owner.abandoned.finish_use(ticket)
        if detached:
            self._owner.abandoned.close_released_resources()
        return detached

    def resource_uses(self, run_id: str | None = None) -> tuple[ResourceUseTicket, ...]:
        """Read actual external users, including borrowed clients with no owned close handle."""
        with self._owner._lock:
            state = self._owner._state
            if run_id is not None and run_id not in state.runs:
                raise KeyError(run_id)
            return tuple(
                item
                for item in state.resource_uses.values()
                if run_id is None or _is_descendant(state, item.run_id, run_id)
            )

    def seal_idle_for_cleanup(self, resource_id: str) -> bool:
        """Seal this idle binding before retiring its sink while other devices still run."""
        with self._owner._lock:
            resource = self._owner._state.resources[resource_id]
            if not self._owner._state.closing or resource.users:
                return False
            resource.sealed = True
            return True

    def claim_resource_close(
        self, resource_id: str, *, resume: bool = False, binding_only: bool = False
    ) -> ResourceCloseTicket | None:
        """Seal users. Binding revocation retains the actual resource until its users exit."""
        with self._owner._lock:
            state = self._owner._state
            resource = state.resources.get(resource_id)
            if resource is None:
                return None
            resource.sealed = True
            if binding_only and (
                not state.closing or not resource_id.startswith("device-physical:")
            ):
                return None
            if (
                (resource.users and not binding_only)
                or resource.closed
                or resource.close_ticket is not None
            ):
                return None
            if bool(resource.close_attempts) != resume:
                return None
            ticket = ResourceCloseTicket(resource_id, self._owner._next())
            resource.close_ticket = ticket
            resource.close_attempts += 1
            resource.close_thread_id = get_ident()
            return ticket

    def admit_cleanup_step(
        self, ticket: ResourceCloseTicket, budget: ControlBudget, *, retry: bool
    ) -> bool:
        """Admit original work on the actual close worker; charge only retries."""
        with self._owner._lock:
            now = now_iso()
            resource = self._owner._state.resources.get(ticket.resource_id)
            current = self._owner.read_budget(self._owner.runtime_id, "cleanup")
            if (
                resource is None
                or resource.close_ticket != ticket
                or resource.close_thread_id != get_ident()
                or current is None
                or current.budget_id != budget.budget_id
                or current.deadline_at != budget.deadline_at
                or current.deadline_delivered
                or now >= current.deadline_at
                or type(retry) is not bool
            ):
                return False
            if retry:
                return (
                    self._owner.claim_budget_attempt(current.scope_id, "cleanup", now=now)
                    is not None
                )
            return True

    def snapshot(self) -> tuple[ResourceSnapshot, ...]:
        """Read real usage and close progress, including failed creation before any Run."""
        with self._owner._lock:
            return tuple(
                ResourceSnapshot(
                    key,
                    value.run_id,
                    value.sealed,
                    value.closed,
                    len(value.users),
                    value.close_ticket,
                    value.handle,
                    value.close_attempts,
                    value.close_thread_id,
                    value.first_outcome,
                    value.latest_outcome,
                )
                for key, value in self._owner._state.resources.items()
            )

    def finish_resource_close(
        self, ticket: ResourceCloseTicket, *, closed: bool, outcome: object = None
    ) -> bool:
        """Record actual close outcome; failure remains sealed and available for explicit retry."""
        if type(closed) is not bool:
            raise ValueError("Close evidence must be boolean.")
        with self._owner._lock:
            resource = self._owner._state.resources.get(ticket.resource_id)
            if resource is None:
                return self._owner.abandoned.finish_resource(ticket)
            if resource.close_ticket != ticket:
                return False
            if resource.close_thread_id != get_ident():
                raise RuntimeError("Only the actual close thread may report its return.")
            resource.closed = closed
            resource.close_ticket = None
            resource.close_thread_id = None
            if resource.first_outcome is None:
                resource.first_outcome = outcome
            resource.latest_outcome = outcome
            return closed

    def release_resource(self, resource_id: str) -> bool:
        """Forget only actually closed resources after every real user has exited."""
        with self._owner._lock:
            resource = self._owner._state.resources.get(resource_id)
            if resource is None:
                return True
            if not resource.closed or resource.users or resource.close_ticket is not None:
                return False
            del self._owner._state.resources[resource_id]
            return True

    def _construction_publishable(self, ticket: ConstructionTicket) -> bool:
        return not _execution_blocked(self._owner._state, ticket.run_id) and (
            ticket.run_id is None or ticket.generation == self._owner._generation(ticket.run_id)
        )

    def _usable_resources(self, ids: tuple[str, ...], run_id: str | None) -> tuple[_Resource, ...]:
        resources = tuple(self._owner._state.resources[key] for key in ids)
        ancestors = _ancestor_ids(self._owner._state, run_id) if run_id is not None else ()
        sealed = tuple(
            key
            for key, resource in zip(ids, resources, strict=True)
            if resource.sealed or resource.closed
        )
        if sealed:
            raise ResourceUseSealed(sealed)
        if any(
            resource.run_id is not None and resource.run_id not in ancestors
            for resource in resources
        ):
            raise ValueError("Resource belongs to another Run scope.")
        return resources
