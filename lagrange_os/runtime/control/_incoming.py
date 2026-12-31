"""Original evidence order and immediate anomaly containment under the Runtime control lock."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from lagrange_os.runtime.control._state import (
    AcceptanceTicket,
    InvocationRequest,
    _ancestor_ids,
    _identity,
    _Invocation,
    _member_ids,
    _revision,
    _same_members,
    _unflushed_local_guards,
    _validate_scope_evidence,
)
from lagrange_os.runtime.control.incoming import (
    AnomalyMetadata,
    IsolationSource,
    OperationEvidence,
)

if TYPE_CHECKING:
    from lagrange_os.runtime.control.controller import RuntimeControl


class IncomingControl:
    """Original evidence order and immediate anomaly containment under the Runtime control lock."""

    def __init__(self, owner: RuntimeControl) -> None:
        self._owner = owner

    def seal_anomaly_ingress(self) -> bool:
        """End new source admission before final reporting while storage remains usable."""
        with self._owner._lock:
            state = self._owner._state
            if state.anomaly_ingress_sealed:
                return True
            if _unflushed_local_guards(state, frozenset(state.runs)) or state.resource_uses:
                return False
            state.anomaly_ingress_sealed = True
            return True

    def record_operation_evidence(
        self,
        run_id: str,
        operation_id: str,
        *,
        committed_revision: int,
        source_revision: int | None,
        error_digest: str | None,
        device_id: str | None,
        dispatch_epoch: int | None,
        stopped_business_failure: bool,
    ) -> None:
        """Publish a domain-verified summary only after its actual fact commit confirms."""
        _identity(operation_id)
        _revision(committed_revision)
        if source_revision is not None:
            _revision(source_revision)
        with self._owner._lock:
            if run_id not in self._owner._state.runs:
                return
            key = run_id, operation_id
            previous = self._owner._operation_evidence.get(key)
            if previous is not None and previous.committed_revision > committed_revision:
                return
            self._owner._operation_evidence[key] = OperationEvidence(
                run_id,
                operation_id,
                committed_revision,
                source_revision,
                error_digest,
                device_id,
                dispatch_epoch,
                stopped_business_failure,
            )
            self._owner._trim(self._owner._operation_evidence)

    def read_operation_evidence(self, run_id: str, operation_id: str) -> OperationEvidence | None:
        """Read confirmed original evidence; absence requires the conservative control path."""
        with self._owner._lock:
            return self._owner._operation_evidence.get((run_id, operation_id))

    def matches_business_failure(
        self,
        run_id: str,
        operation_id: str,
        *,
        error_digest: str,
        device_ids: tuple[str, ...],
    ) -> bool:
        """Allow soft treatment only from a matching confirmed, physically settled original."""
        with self._owner._lock:
            evidence = self._owner._operation_evidence.get((run_id, operation_id))
            if (
                evidence is None
                or not evidence.stopped_business_failure
                or evidence.error_digest != error_digest
            ):
                return False
            if evidence.device_id is not None and device_ids != (evidence.device_id,):
                return False
            if evidence.device_id is None and device_ids:
                return False
            if evidence.device_id is not None:
                device = self._owner._state.devices.get(evidence.device_id)
                if (
                    device is None
                    or not device.ready
                    or device.dispatch_epoch != evidence.dispatch_epoch
                ):
                    return False
            return not any(
                "recovery" in self._owner._run(key).cutoff_kinds
                for key in _ancestor_ids(self._owner._state, run_id)
            )

    def contain_execution(
        self,
        run_id: str,
        operation_id: str,
        *,
        device_id: str,
        dispatch_epoch: int | None,
        source_digest: str,
        app_responding: bool = False,
    ) -> bool:
        """Contain an uncertain original once; repeated A/B evidence cannot cycle generations."""
        _identity(operation_id)
        _identity(source_digest)
        with self._owner._lock:
            key = run_id, operation_id, dispatch_epoch
            if not self._owner.is_current_run(run_id) or key in self._owner._contained_executions:
                return False
            # A declared failure response keeps its owner alive to request human approval.
            # Retain the operation fence below, including for a still-running provider.
            if not app_responding:
                self._owner.cutoff(
                    self._owner._run(run_id).root_id,
                    kind="recovery",
                    reason="original execution uncertain",
                    event_id=f"{operation_id}:{dispatch_epoch}:{source_digest}",
                )
                self._contain_targets(run_id, operation_id, None, ())
            device = self._owner._state.devices.get(device_id)
            if (
                device is not None
                and device.run_id == self._owner._run(run_id).root_id
                and device.dispatch_epoch == dispatch_epoch
            ):
                if "operation" not in device.fence_reasons:
                    self._owner.devices.fence_device(
                        device_id, reason="operation", operation=(run_id, operation_id)
                    )
                elif device.fenced_operation == (run_id, operation_id):
                    device.isolation_id = str(self._owner._next())
            self._owner._contained_executions[key] = (
                device.fence_revision
                if device is not None and device.dispatch_epoch == dispatch_epoch
                else 0
            )
            return True

    def original_fence_revision(
        self, run_id: str, operation_id: str, dispatch_epoch: int | None
    ) -> int:
        """Read the historical dispatch's fence stamp, never a later owner's permission."""
        with self._owner._lock:
            return self._owner._contained_executions.get((run_id, operation_id, dispatch_epoch), 0)

    def contain_anomaly(
        self,
        anomaly_id: str,
        revision: int,
        identity_digest: str,
        containment_digest: str,
        *,
        run_id: str | None,
        root_run_id: str | None = None,
        device_ids: tuple[str, ...],
        operation_id: str | None,
        action_id: str | None,
        isolation_sources: tuple[IsolationSource, ...] = (),
    ) -> AnomalyMetadata:
        """Fence actual devices and calls before any storage access."""
        with self._owner._lock:
            state = self._owner._state
            if state.anomaly_ingress_sealed:
                raise RuntimeError("Runtime anomaly ingress is closed.")
            target = run_id if run_id in state.runs else root_run_id
            if (
                not self._owner.is_current_run(target)
                if target is not None
                else run_id is not None or operation_id is not None or action_id is not None
            ):
                return AnomalyMetadata(revision, identity_digest, containment_digest, run_id, ())
            sources = (
                dict(zip(device_ids, isolation_sources, strict=True)) if isolation_sources else {}
            )
            if sources:
                device_ids = tuple(
                    key
                    for key in device_ids
                    if sources[key].key not in self._owner.devices.released_isolations
                )
                if not device_ids:
                    return AnomalyMetadata(
                        revision, identity_digest, containment_digest, run_id, ()
                    )
                if len(device_ids) != len(sources):
                    # The persisted route can belong to a released device. Only
                    # the still-contained peers can select current calls and roots.
                    run_id = root_run_id = operation_id = action_id = None
            previous = self._previous_containment(
                anomaly_id,
                AnomalyMetadata(revision, identity_digest, containment_digest, run_id, device_ids),
                sources,
            )
            if previous is not None:
                return previous
            roots = {self._owner._run(run_id).root_id} if run_id in state.runs else set()
            if root_run_id is not None and root_run_id in state.runs:
                roots.add(root_run_id)
            for device_id in device_ids:
                device = state.devices.get(device_id)
                if device is not None and device.run_id is not None:
                    roots.add(self._owner._run(device.run_id).root_id)
            for root_id in sorted(roots):
                self._owner.cutoff(
                    root_id,
                    kind="recovery",
                    reason="original anomaly containment",
                    event_id=f"{anomaly_id}:{containment_digest}",
                )
            affected, branches = self._contain_targets(run_id, operation_id, action_id, device_ids)
            for device_id in device_ids:
                if device_id in state.devices:
                    if sources:
                        state.devices[device_id].isolated_anomalies[anomaly_id] = sources[device_id]
                    self._owner.devices.fence_device(device_id, reason="anomaly")
            metadata = AnomalyMetadata(
                revision,
                identity_digest,
                containment_digest,
                run_id,
                device_ids,
                tuple(sorted(roots)),
                affected,
                branches,
            )
            self._owner._anomalies[anomaly_id] = metadata
            return metadata

    def _previous_containment(
        self, anomaly_id: str, current: AnomalyMetadata, sources: dict[str, IsolationSource]
    ) -> AnomalyMetadata | None:
        """Keep heartbeat identity while allowing a fresh fault after an operator release."""
        previous = self._owner._anomalies.get(anomaly_id)
        if previous is None or previous.identity_digest != current.identity_digest:
            return None
        if len(current.device_ids) < len(sources) and current.revision == previous.revision:
            return replace(previous, device_ids=current.device_ids, affected_root_run_ids=())
        if (
            previous.device_ids != current.device_ids
            or previous.run_id is None
            and current.run_id is not None
        ):
            return None
        devices = self._owner._state.devices
        if any(
            key in devices and anomaly_id not in devices[key].isolated_anomalies
            for key in current.device_ids
            if key in sources
        ):
            return None
        if current.revision <= previous.revision:
            return previous
        if previous.containment_digest != current.containment_digest:
            return None
        for key in current.device_ids:
            if key in devices and key in sources:
                devices[key].isolated_anomalies[anomaly_id] = sources[key]
        previous = replace(previous, revision=current.revision)
        self._owner._anomalies[anomaly_id] = previous
        return previous

    def begin_anomaly_append(self, run_id: str | None) -> AcceptanceTicket:
        """Protect actual ingress lifetime across the append without retaining a report."""
        with self._owner._lock:
            if self._owner._state.anomaly_ingress_sealed:
                raise RuntimeError("Runtime anomaly ingress is closed.")
            scope = run_id if run_id in self._owner._state.runs else None
            return self._owner.calls.reserve_exec_guard(scope)

    def _contain_targets(
        self,
        run_id: str | None,
        operation_id: str | None,
        action_id: str | None,
        device_ids: tuple[str, ...],
    ) -> tuple[tuple[tuple[str, str, str, int], ...], tuple[str, ...]]:
        """Seal only the original scope under the same lock as the root dispatch gate."""
        calls, branches = self._affected_calls(
            run_id,
            operation_id,
            action_id,
            device_ids,
        )
        root = (
            self._owner._run(run_id).root_id
            if run_id is not None and run_id in self._owner._state.runs
            else None
        )
        originals = []
        for call in calls:
            call.sealed = True
            request = call.request
            if (
                not call.dispatched
                or request.operation_id is None
                or request.device_id is None
                or request.dispatch_epoch is None
            ):
                continue
            # An archived source may stop a current device owner for safety,
            # but cannot adopt that execution into its original canonical route.
            if run_id is None or self._owner._run(call.ticket.run_id).root_id == root:
                originals.append(
                    (
                        call.ticket.run_id,
                        request.operation_id,
                        request.device_id,
                        request.dispatch_epoch,
                    )
                )
        original_branches = tuple(
            sorted(
                branch
                for branch in branches
                if run_id is None or self._owner._run(branch).root_id == root
            )
        )
        return tuple(originals), original_branches

    def _affected_calls(
        self,
        run_id: str | None,
        operation_id: str | None,
        action_id: str | None,
        device_ids: tuple[str, ...],
    ) -> tuple[tuple[_Invocation, ...], set[str]]:
        """A child fault interrupts its top branch; a precise root fault stays precise."""
        root = (
            self._owner._run(run_id).root_id
            if run_id is not None and run_id in self._owner._state.runs
            else None
        )
        whole_root = (
            root if run_id == root and not (operation_id or action_id or device_ids) else None
        )
        calls = tuple(
            call
            for call in self._owner._state.invocations.values()
            if call.request.kind == "invoke"
        )
        selected = {
            call.ticket.call_id
            for call in calls
            if self._matches_target(call.request, run_id, operation_id, action_id, device_ids)
        }
        if whole_root is not None:
            selected.update(
                call.ticket.call_id
                for call in calls
                if self._owner._run(call.ticket.run_id).root_id == whole_root
            )
        sources = {call.ticket.run_id for call in calls if call.ticket.call_id in selected}
        branches = {
            branch
            for source in sources
            if (run_id is None or root is not None)
            and (branch := self._top_branch(source)) is not None
        }
        stop_branches: set[str] = set()
        if run_id is not None and root is not None and run_id != root:
            branch = self._top_branch(run_id)
            assert branch is not None
            branches.add(branch)
            stop_branches.add(branch)
        return tuple(
            call
            for call in calls
            if call.ticket.call_id in selected
            or any(
                branch in _ancestor_ids(self._owner._state, call.ticket.run_id)
                for branch in stop_branches
            )
        ), branches

    @staticmethod
    def _matches_target(
        request: InvocationRequest,
        run_id: str | None,
        operation_id: str | None,
        action_id: str | None,
        device_ids: tuple[str, ...],
    ) -> bool:
        if request.device_id in device_ids:
            return True
        if request.run_id != run_id:
            return False
        return (
            operation_id is not None
            and request.operation_id == operation_id
            or action_id is not None
            and request.execution_id == action_id
        )

    def _top_branch(self, run_id: str) -> str | None:
        current = run_id
        root = self._owner._run(current).root_id
        while (parent := self._owner._run(current).parent_id) is not None and parent != root:
            current = parent
        return current if current != root else None

    def contain_original_branches(
        self,
        root_run_id: str,
        branch_run_ids: tuple[str, ...],
        *,
        generation: int,
        source_revisions: tuple[tuple[str, int], ...],
    ) -> bool:
        """Continue only branches named by an exact canonical original-route read."""
        _validate_scope_evidence(source_revisions)
        with self._owner._lock:
            members = _member_ids(self._owner._state, root_run_id)
            if (
                generation != self._owner._generation(root_run_id)
                or "recovery" not in self._owner._run(root_run_id).cutoff_kinds
                or not _same_members(members, source_revisions)
            ):
                return False
            for branch in branch_run_ids:
                if branch not in members or self._owner._run(branch).parent_id != root_run_id:
                    raise ValueError(
                        "Original containment must name a top-level branch in its root."
                    )
            for branch in branch_run_ids:
                self._contain_targets(branch, None, None, ())
            return True

    def read_anomaly_metadata(self, anomaly_id: str) -> AnomalyMetadata | None:
        """Read the original source route without consulting a device's later owner."""
        with self._owner._lock:
            return self._owner._anomalies.get(anomaly_id)
