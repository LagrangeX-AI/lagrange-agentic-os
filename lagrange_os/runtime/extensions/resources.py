"""Lock-free orchestration of extension handles owned atomically by RuntimeControl."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from inspect import iscoroutinefunction
from json import dumps

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import deep_copy_contract_value
from lagrange_os.common.time import now, now_iso, parse_iso
from lagrange_os.extensions.interfaces import (
    ExtensionResourceOwner,
    ExtensionResourceRegistrar,
    ResourceCleanup,
)
from lagrange_os.runtime.contracts.close_report import ExtensionResourceReport
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control import (
    ConstructionResult,
    ConstructionTicket,
    ResourceSnapshot,
    RuntimeControl,
)
from lagrange_os.runtime.storage import StorageError


@dataclass(frozen=True)
class _ResourceHandle:
    """Actual cleanup references; control stores these opaquely and never calls them."""

    owner: ExtensionResourceOwner
    extension_id: str
    resource_id: str
    close: ResourceCleanup
    resume: ResourceCleanup | None = None


@dataclass(frozen=True)
class _Registrar:
    registry: _ExtensionResources
    owner: ExtensionResourceOwner
    extension_id: str
    construction: ConstructionTicket

    def register(
        self,
        resource_id: str,
        close: ResourceCleanup,
        *,
        resume: ResourceCleanup | None = None,
    ) -> None:
        """Transfer an actual resource to the original still-running factory reservation."""
        self.registry.register(
            self.owner,
            self.extension_id,
            resource_id,
            close,
            construction=self.construction,
            resume=resume,
        )


class _ExtensionResources:
    """Project original handles and errors from the sole local control owner.

    This object has no lifecycle dictionaries, locks, counters or cached closed
    flags. Callback execution and report construction occur after control returns.
    """

    def __init__(
        self, control: RuntimeControl, runtime_instance_id: str, *, call_timeout_s: float = 30.0
    ) -> None:
        if control.runtime_id != runtime_instance_id:
            raise ValueError("Resource registry and Runtime control identity differ.")
        self._control = control
        self._runtime_instance_id = runtime_instance_id
        Deadline(call_timeout_s)
        self._call_timeout_s = call_timeout_s

    def begin(
        self,
        owner: ExtensionResourceOwner,
        construction_id: str,
        *,
        resource_ids: tuple[str, ...] = (),
    ) -> ConstructionTicket:
        """Reserve before scheduling a factory; ``enter`` belongs to its actual worker."""
        return self._control.resources.reserve_construction(
            construction_id, run_id=self._run_id(owner), resource_ids=resource_ids
        )

    def enter(self, ticket: ConstructionTicket) -> None:
        """Claim the real factory thread immediately before invoking provider code."""
        if not self._control.resources.start_construction(ticket):
            raise RuntimeContractError(
                "runtime.extension.resource_registration_closed",
                "Original factory reservation is unavailable or publication is sealed.",
            )

    def finish(self, ticket: ConstructionTicket) -> ConstructionResult:
        """Finish only when the real factory exits; transfer remains even when publication fails."""
        return self._control.resources.finish_construction(ticket)

    def publish(self, ticket: ConstructionTicket) -> None:
        """Require the original factory generation without releasing its resource users."""
        if not self._control.resources.claim_factory_publish(ticket):
            raise RuntimeContractError(
                "runtime.extension.resource_registration_closed",
                "Factory resources are retained for cleanup after publication was sealed.",
            )

    def registrar(
        self, owner: ExtensionResourceOwner, extension_id: str, *, construction: ConstructionTicket
    ) -> ExtensionResourceRegistrar:
        """Bind provider registration to an explicit original construction reservation."""
        if construction.run_id != self._run_id(owner):
            raise ValueError("Factory reservation belongs to another resource owner.")
        return _Registrar(self, owner, extension_id, construction)

    def register(
        self,
        owner: ExtensionResourceOwner,
        extension_id: str,
        resource_id: str,
        close: ResourceCleanup,
        *,
        construction: ConstructionTicket,
        resume: ResourceCleanup | None = None,
    ) -> None:
        """Transfer real callbacks, retaining the factory itself as a user until actual exit."""
        if construction.run_id != self._run_id(owner):
            raise ValueError("Factory reservation belongs to another resource owner.")
        if (
            type(resource_id) is not str
            or not resource_id.strip()
            or type(extension_id) is not str
            or not extension_id.strip()
            or not _synchronous(close)
            or resume is not None
            and not _synchronous(resume)
        ):
            raise RuntimeContractError(
                "runtime.extension.resource_invalid",
                "Resource identities and synchronous cleanup callbacks are required.",
            )
        handle = _ResourceHandle(owner, extension_id, resource_id, close, resume)
        self._control.resources.register_construction_resource(
            construction, _resource_id(owner, extension_id, resource_id), handle=handle
        )

    def adopt_owned(
        self,
        owner: ExtensionResourceOwner,
        extension_id: str,
        resource_id: str,
        close: ResourceCleanup,
        *,
        resume: ResourceCleanup | None = None,
    ) -> None:
        """Transfer an already-created core resource; provider factories use their registrar."""
        run_id = self._run_id(owner)
        if (
            not extension_id.strip()
            or not resource_id.strip()
            or not _synchronous(close)
            or resume is not None
            and not _synchronous(resume)
        ):
            raise ValueError("Core resource transfer requires valid synchronous callbacks.")
        self._control.resources.register_resource(
            _resource_id(owner, extension_id, resource_id),
            run_id=run_id,
            handle=_ResourceHandle(owner, extension_id, resource_id, close, resume),
        )

    def resource_ids(
        self, owner: ExtensionResourceOwner, extension_id: str | None = None
    ) -> tuple[str, ...]:
        """Return canonical control identities for actual invocation/factory resource use."""
        self._run_id(owner)
        return tuple(
            item.resource_id
            for item in self._resources(owner)
            if extension_id is None or _handle(item).extension_id == extension_id
        )

    def stop_registration(self, owner: ExtensionResourceOwner) -> None:
        """Seal new reservations through the same scope operation that closes execution."""
        self._control.cutoff(
            self._run_id(owner),
            kind="close",
            reason="Extension resource owner is closing.",
            event_id=f"resource-close:{owner.kind}:{owner.owner_id}",
        )

    def close(
        self, owner: ExtensionResourceOwner, *, extension_ids: frozenset[str] | None = None
    ) -> tuple[StructuredError, ...]:
        """Attempt each eligible resource once; continue only an explicitly resumable failure."""
        self.stop_registration(owner)
        deadline = Deadline(self._call_timeout_s)
        for snapshot in reversed(self._resources(owner)):
            if snapshot.closed or snapshot.close_ticket is not None:
                continue
            handle = _handle(snapshot)
            if extension_ids is not None and handle.extension_id not in extension_ids:
                continue
            resume = snapshot.close_attempts > 0
            callback = handle.resume if resume else handle.close
            if callback is None:
                continue
            if resume and (
                self._control.read_budget(owner.owner_id, "cleanup") is None
                or self._control.claim_budget_attempt(owner.owner_id, "cleanup", now=now_iso())
                is None
            ):
                continue
            ticket = self._control.resources.claim_resource_close(
                snapshot.resource_id, resume=resume
            )
            if ticket is None:
                continue
            error = None
            try:
                remaining = deadline.remaining()
                budget = self._control.read_budget(owner.owner_id, "cleanup")
                if budget is not None:
                    left = (
                        parse_iso(budget.deadline_at, "cleanup.deadline_at") - now()
                    ).total_seconds()
                    # An initial safe resource release remains allowed after the
                    # automatic retry budget expires. Resume admission is above.
                    if left > 0:
                        remaining = min(remaining, left)
                callback(timeout_s=remaining)
            except BaseException as failure:
                error = StructuredError(
                    "runtime.extension.resource_close_failed",
                    "Extension-owned resource cleanup failed.",
                    source="runtime",
                    details={
                        "owner_kind": owner.kind,
                        "owner_id": owner.owner_id,
                        "extension_id": handle.extension_id,
                        "resource_id": handle.resource_id,
                        **(
                            {"provider_code": failure.code}
                            if isinstance(failure, StorageError)
                            else {}
                        ),
                    },
                )
            self._control.resources.finish_resource_close(
                ticket, closed=error is None, outcome=error
            )
        return tuple(
            report.error
            for report in self.reports(owner)
            if report.status != "closed" and report.error is not None
        )

    def abandon(self, owner: ExtensionResourceOwner, extension_ids: frozenset[str]) -> None:
        """Transfer selected software handles; active callbacks retain their original object."""
        for item in self._resources(owner):
            handle = _handle(item)
            if item.closed or handle.extension_id not in extension_ids:
                continue
            callback = handle.close if item.close_attempts == 0 else handle.resume
            late = partial(callback, timeout_s=self._call_timeout_s) if callback else None
            if self._control.abandoned.detach_resource(item.resource_id, late):
                self._control.abandoned.degraded(
                    owner.owner_id,
                    "extension_resource",
                    item.resource_id,
                    "close_failed" if item.first_outcome else "grace_expired",
                )

    def defer_held_runtime_resources(
        self, owner: ExtensionResourceOwner, ids: frozenset[str]
    ) -> None:
        """Leave handles exclusively held by detached calls with their actual final user."""
        for item in self._resources(owner):
            handle = _handle(item)
            if handle.extension_id in ids and item.user_count > 0 and not item.closed:
                self._control.abandoned.detach_resource(
                    item.resource_id, partial(handle.close, timeout_s=self._call_timeout_s)
                )

    def close_candidates(
        self, owner: ExtensionResourceOwner, ids: frozenset[str]
    ) -> tuple[tuple[str, bool, int, bool], ...]:
        """Describe new close opportunities after actual users or attempts return."""
        return tuple(
            (item.resource_id, item.sealed, item.user_count, item.close_attempts > 0)
            for item in self._resources(owner)
            if not item.closed and _handle(item).extension_id in ids
        )

    def reports(
        self, owner: ExtensionResourceOwner | None = None
    ) -> tuple[ExtensionResourceReport, ...]:
        """Project immutable actual closure evidence; never infer success from timeout."""
        return tuple(_report(item) for item in self._resources(owner))

    def release(self, owner: ExtensionResourceOwner) -> None:
        """Discard only actually closed handles; original pending users stay owned by control."""
        for snapshot in self._resources(owner):
            if snapshot.closed:
                self._control.resources.release_resource(snapshot.resource_id)

    def release_settled(self) -> None:
        """Discard closed resource references without retaining a second success ledger."""
        for snapshot in self._resources():
            if snapshot.closed:
                self._control.resources.release_resource(snapshot.resource_id)

    def snapshot_and_release_settled(self) -> tuple[ExtensionResourceReport, ...]:
        """Release only the exact closed snapshots returned in this report."""
        snapshots = self._resources()
        reports = tuple(_report(item) for item in snapshots)
        for snapshot in snapshots:
            if snapshot.closed:
                self._control.resources.release_resource(snapshot.resource_id)
        return reports

    def settled(self, owner: ExtensionResourceOwner) -> bool:
        """Require actual factory exit and closure of every retained resource."""
        return not self.construction_pending(owner) and all(
            item.closed for item in self._resources(owner)
        )

    def pending_constructions(self) -> tuple[ExtensionResourceOwner, ...]:
        """Read pending Runtime/Run factory owners directly from control reservations."""
        return tuple(
            dict.fromkeys(
                ExtensionResourceOwner("run", item.ticket.run_id)
                if item.ticket.run_id is not None
                else ExtensionResourceOwner("runtime", self._runtime_instance_id)
                for item in self._control.resources.constructions()
            )
        )

    def construction_pending(self, owner: ExtensionResourceOwner) -> bool:
        """Read actual construction responsibility, including a scheduled but unentered worker."""
        run_id = self._run_id(owner)
        return any(item.ticket.run_id == run_id for item in self._control.resources.constructions())

    def close_in_progress(self, owner: ExtensionResourceOwner) -> bool:
        """Report actual active close calls independently of a caller's wait timeout."""
        return any(item.close_ticket is not None for item in self._resources(owner))

    def close_attempted(self, owner: ExtensionResourceOwner) -> bool:
        """Read original close attempt evidence from the sole lifecycle owner."""
        return any(item.close_attempts > 0 for item in self._resources(owner))

    def owns_thread(self, thread_id: int) -> bool:
        """Detect reentrant close only from actual factory/close workers."""
        return any(
            item.thread_id == thread_id for item in self._control.resources.constructions()
        ) or any(item.close_thread_id == thread_id for item in self._resources())

    def _run_id(self, owner: ExtensionResourceOwner) -> str | None:
        if not isinstance(owner, ExtensionResourceOwner):
            raise TypeError("An explicit extension resource owner is required.")
        if owner.kind == "runtime":
            if owner.owner_id != self._runtime_instance_id:
                raise ValueError("Resource belongs to another Runtime.")
            return None
        return owner.owner_id

    def _resources(
        self, owner: ExtensionResourceOwner | None = None
    ) -> tuple[ResourceSnapshot, ...]:
        if owner is not None:
            self._run_id(owner)
        return tuple(
            item
            for item in self._control.resources.snapshot()
            if isinstance(item.handle, _ResourceHandle)
            and (owner is None or item.handle.owner == owner)
        )


def _resource_id(owner: ExtensionResourceOwner, extension_id: str, resource_id: str) -> str:
    return "extension:" + dumps(
        (owner.kind, owner.owner_id, extension_id, resource_id), separators=(",", ":")
    )


def _synchronous(callback: object) -> bool:
    return (
        callable(callback)
        and not iscoroutinefunction(callback)
        and not iscoroutinefunction(getattr(callback, "__call__", None))
    )


def _handle(snapshot: ResourceSnapshot) -> _ResourceHandle:
    assert isinstance(snapshot.handle, _ResourceHandle)
    return snapshot.handle


def _report(snapshot: ResourceSnapshot) -> ExtensionResourceReport:
    handle = _handle(snapshot)
    first = snapshot.first_outcome if isinstance(snapshot.first_outcome, StructuredError) else None
    latest = (
        snapshot.latest_outcome if isinstance(snapshot.latest_outcome, StructuredError) else None
    )
    return ExtensionResourceReport(
        handle.owner,
        handle.extension_id,
        handle.resource_id,
        "closed" if snapshot.closed else "failed" if first is not None else "pending",
        deep_copy_contract_value(first),
        deep_copy_contract_value(latest),
    )
