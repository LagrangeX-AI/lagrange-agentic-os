"""Device views over canonical facts and RuntimeControl's sole permission owner."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial

from lagrange_os.common.errors import StructuredError
from lagrange_os.device_api.execution import DeviceProfile
from lagrange_os.harness.devices.contracts import DeviceCapabilityGrant, RunDeviceView
from lagrange_os.harness.devices.interfaces import (
    RuntimeDeviceBridge,
    RuntimeDeviceResolveRequest,
    RuntimeDeviceResolveResult,
)
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    device_execution_has_ended,
    operation_requires_settlement,
    requested_failure_response,
)
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.control import DeviceLease

from ._device_bridge_helpers import _resolve_error
from ._device_scope import _RunDeviceScope
from .device_executor_adapter import RuntimeDeviceExecutorAdapter
from .device_resources import RuntimeDeviceResources


class RunScopedDeviceBridge:
    """Narrow immutable grants without copying Run ownership or Operation facts."""

    def __init__(
        self,
        device_profiles: Iterable[DeviceProfile],
        *,
        root_run_id: str,
        resources: RuntimeDeviceResources,
        diagnostics: RuntimeDiagnostics,
        shared_scope: _RunDeviceScope,
        run_id: str | None = None,
        device_grants: tuple[DeviceCapabilityGrant, ...] | None = None,
    ) -> None:
        self._resources = resources
        self.root_run_id = root_run_id
        self.run_id = run_id or root_run_id
        self._scope = shared_scope
        self._diagnostics = diagnostics
        if shared_scope.control.snapshot(self.run_id).root_run_id != root_run_id:
            raise ValueError("Device view must belong to its registered root.")
        self._profiles_by_device_id = {
            instance.device_id: profile
            for profile in device_profiles
            for instance in profile.topology.instances
        }
        self._grants = (
            None
            if device_grants is None
            else {item.device_id: frozenset(item.capabilities) for item in device_grants}
        )

    def scoped(
        self,
        device_grants: tuple[DeviceCapabilityGrant, ...],
        *,
        run_id: str,
    ) -> RunScopedDeviceBridge:
        """Atomically claim the selected child's branch after grant narrowing."""
        control = self._scope.control
        if control.parent_run_id(run_id) != self.run_id:
            raise RuntimeContractError(
                "runtime.device.run_parent_conflict", "Child ancestry conflicts."
            )
        for grant in device_grants:
            if not self.owns_device_binding(grant.device_id) or (
                self._grants is not None
                and not set(grant.capabilities).issubset(self._grants.get(grant.device_id, ()))
            ):
                raise RuntimeContractError(
                    "runtime.device.scope_exceeded", "Child grant exceeds its parent."
                )
        if (
            device_grants
            and control.devices.claim_device_branch(
                tuple(item.device_id for item in device_grants), run_id
            )
            is None
        ):
            raise RuntimeContractError(
                "runtime.device.branch_control_conflict", "Device belongs to another active branch."
            )
        return RunScopedDeviceBridge(
            self._profiles_by_device_id.values(),
            root_run_id=self.root_run_id,
            resources=self._resources,
            diagnostics=self._diagnostics,
            shared_scope=self._scope,
            run_id=run_id,
            device_grants=device_grants,
        )

    def _selected(self, device_id: str) -> bool:
        return (
            device_id in self._profiles_by_device_id
            and (self._grants is None or device_id in self._grants)
            and self._scope.control.devices.device_in_scope(device_id, self.run_id)
        )

    def run_device_views(self) -> tuple[RunDeviceView, ...]:
        """Project selection and current physical evidence without granting use."""
        snapshot = self._scope.control.snapshot(self.run_id)
        catalogue = {
            item.device_id: item
            for profile in self._profiles_by_device_id.values()
            for item in profile.world_devices()
        }
        views = []
        for device_id in sorted(catalogue):
            if not self._selected(device_id):
                continue
            lease = self._scope.control.devices.device_snapshot(device_id)
            facts = self._resources.facts(device_id)
            assert lease is not None and facts is not None
            local = catalogue[device_id]
            profile = local.properties.get("authorized_profile")
            views.append(
                RunDeviceView(
                    device_id=device_id,
                    device_type=local.device_type,
                    authorized_profile=profile if isinstance(profile, str) else None,
                    capabilities=tuple(
                        item
                        for item in local.capabilities
                        if self._grants is None or item.name in self._grants[device_id]
                    ),
                    runtime_status=(
                        "inactive"
                        if snapshot.closing
                        else "initializing"
                        if facts.initialization_state == "pending"
                        else facts.initialization_state
                    ),
                    connected=facts.connected,
                    fenced=lease.fenced or snapshot.blocked,
                )
            )
        return tuple(views)

    def device_available(self, device_id: str) -> bool:
        """Inspect current selection eligibility without acquiring a lease."""
        return self._availability_rejection(device_id) is None

    def _availability_rejection(self, device_id: str) -> str | None:
        if device_id not in self._profiles_by_device_id or (
            self._grants is not None and device_id not in self._grants
        ):
            return "device_not_granted"
        lease = self._scope.control.devices.device_snapshot(device_id)
        if lease is not None and lease.run_id is None:
            if self.run_id != self.root_run_id:
                return "owner_out_of_scope"
            if not lease.ready:
                return "device_not_ready"
            if lease.fenced:
                return "device_fenced"
            if self._scope.control.snapshot(self.run_id).blocked:
                return "scope_blocked"
            return None
        return self._scope.control.devices.device_availability_rejection(device_id, self.run_id)

    def bind_device(self, device_id: str, *, run_id: str) -> StructuredError | None:
        """Bind one externally selected ready physical identity through Control."""
        try:
            if self.run_id != self.root_run_id or run_id != self.run_id:
                raise RuntimeContractError(
                    "runtime.device.scope.run_mismatch", "Only the root binds devices."
                )
            if device_id not in self._profiles_by_device_id:
                raise RuntimeContractError(
                    "device.scope.not_found", "Device is outside the selected profile."
                )
            self._resources.acquire(device_id, root_run_id=run_id)
        except RuntimeContractError as error:
            return StructuredError(error.code, str(error), source="runtime_device_bridge")
        return None

    def resolve(self, request: RuntimeDeviceResolveRequest) -> RuntimeDeviceResolveResult:
        """Return an unbound original-handle factory within the current grant."""
        if request.run_id != self.run_id:
            return _resolve_error(request, "device.scope.run_mismatch", "Foreign Run scope.")
        rejections: dict[str, str] = {}
        if request.device_id is not None and request.device_id not in self._profiles_by_device_id:
            rejections[request.device_id] = "device_not_in_profile"
        for device_id in self._profiles_by_device_id:
            if request.device_id is not None and request.device_id != device_id:
                continue
            rejection: str | None = (
                "device_not_granted"
                if self._grants is not None and device_id not in self._grants
                else self._scope.control.devices.device_scope_rejection(device_id, self.run_id)
            )
            if rejection is None:
                rejection = self._availability_rejection(device_id)
            if request.recovery_of:
                original = self._scope.read_operation(self.run_id, request.recovery_of)
                lease = self._scope.control.devices.device_snapshot(device_id)
                key = (self.run_id, request.recovery_of)
                if (
                    original is None
                    or lease is None
                    or (original.ref.run_id, original.ref.operation_id) != key
                    or original.ref.device_id != device_id
                    or original.ref.dispatch_epoch != lease.dispatch_epoch
                    or request.required_capabilities != (requested_failure_response(original),)
                ):
                    rejection = "invalid_recovery_target"
                elif (
                    rejection == "device_fenced"
                    and lease.fenced_operation == key
                    and lease.fence_reasons == ("operation",)
                ):
                    rejection = None
            if rejection is not None:
                rejections[device_id] = rejection
                continue
            executor = self._resources.executor(device_id)
            if executor is None:
                rejections[device_id] = "executor_unavailable"
                continue
            allowed = None if self._grants is None else self._grants[device_id]
            capabilities = frozenset(executor.capability_names())
            if allowed is not None:
                capabilities &= allowed
            if not set(request.required_capabilities).issubset(capabilities):
                rejections[device_id] = (
                    "capability_not_granted"
                    if allowed is not None
                    and not set(request.required_capabilities).issubset(allowed)
                    else "capability_unavailable"
                )
                continue
            adapter = RuntimeDeviceExecutorAdapter(
                executor=executor,
                root_run_id=self.root_run_id,
                run_id=self.run_id,
                scope=self._scope,
                diagnostics=self._diagnostics,
                is_connected=partial(self._resources.is_connected, device_id),
                publish_device_facts=partial(self._resources.publish_status, device_id),
                allowed_capabilities=allowed,
                recovery_source=lease if request.recovery_of else None,
                recovery_of=request.recovery_of,
                recovery_capability=request.required_capabilities[0]
                if request.recovery_of
                else None,
            )
            return RuntimeDeviceResolveResult(
                success=True,
                device=adapter,
                selected_device_id=device_id,
                matched_capabilities=tuple(request.required_capabilities),
            )
        return _resolve_error(
            request,
            "device.resolve.not_found",
            "No available device satisfies the request.",
            rejections=rejections,
        )

    def usage_closed(self) -> bool:
        """Require original Control users and device ownership to have settled."""
        control = self._scope.control
        if self.run_id != self.root_run_id:
            return not any(
                (lease := control.devices.device_snapshot(device_id)) is not None
                and lease.branch_run_id == self.run_id
                for device_id in self._profiles_by_device_id
            )
        return control.snapshot(self.run_id).closing and not any(
            (lease := control.devices.device_snapshot(device_id)) is not None
            and lease.run_id == self.root_run_id
            for device_id in self._profiles_by_device_id
        )

    def _ended_operation(
        self, lease: DeviceLease, versions: tuple[tuple[str, int], ...]
    ) -> OperationRecord | None:
        """Match one ended execution to this lease and guarded scope."""
        key = lease.fenced_operation
        if key is None or key[0] not in dict(versions):
            return None
        original = None
        for operation_id, epoch in lease.fenced_executions:
            record = self._scope.read_operation(key[0], operation_id)
            if (
                record is None
                or (record.ref.run_id, record.ref.operation_id) != (key[0], operation_id)
                or record.ref.device_id != lease.device_id
                or record.ref.dispatch_epoch != epoch
                or not device_execution_has_ended(record)
            ):
                return None
            if operation_id == key[1]:
                original = record
        return original

    def close(self) -> dict[str, StructuredError | None]:
        """Seal the scope and release verified ownership; physical handles remain Runtime-owned."""
        control = self._scope.control
        if self.run_id != self.root_run_id:
            self._release_run_scope(self.run_id)
            return {}
        if not control.snapshot(self.run_id).closing:
            control.cutoff(self.run_id, kind="close", reason="device scope close")
        evidence = self._scope.source_revisions(self.root_run_id)
        results: dict[str, StructuredError | None] = {}
        for device_id in self._profiles_by_device_id:
            lease = control.devices.device_snapshot(device_id)
            if lease is None or lease.run_id != self.root_run_id:
                continue
            ended = self._ended_operation(lease, evidence)
            guard = self._scope.physical_guard(evidence, None)
            released = guard(
                partial(
                    control.devices.release_device,
                    lease,
                    source_revisions=evidence,
                    ended_operation=lease.fenced_operation if ended is not None else None,
                )
            )
            self._resources.publish_status(device_id)
            results[device_id] = (
                None
                if released
                else StructuredError(
                    "device.close.pending",
                    "Original device responsibility is still pending.",
                    source="runtime_device_bridge",
                )
            )
        return results

    def fence_device(self, device_id: str, *, run_id: str) -> int:
        """Fence a registered binding; return the original fence revision."""
        if run_id != self.run_id or not self._selected(device_id):
            raise RuntimeContractError("runtime.device.scope_exceeded", "Foreign device binding.")
        lease = self._scope.control.devices.fence_device_for_run(device_id, run_id)
        if lease is None:
            raise RuntimeContractError(
                "runtime.device.scope_closed", "The original Run no longer permits device control."
            )
        self._resources.publish_status(device_id)
        return lease.fence_revision

    def clear_device_fence(self, device_id: str, *, expected_epoch: int) -> bool:
        """Release the exact fence against verified current root facts."""
        control = self._scope.control
        lease = control.devices.device_snapshot(device_id)
        if (
            lease is None
            or lease.fence_revision != expected_epoch
            or lease.run_id != self.root_run_id
        ):
            return False
        versions = self._scope.source_revisions(self.root_run_id)
        bound = "operation" in lease.fence_reasons
        if bound:
            # Mixed reasons and human/inferred proofs need Recovery's own generation check.
            original = self._ended_operation(lease, versions)
            if (
                lease.fence_reasons != ("operation",)
                or original is None
                or original.ref.run_id != self.run_id
                or operation_requires_settlement(original)
                or original.verified_effect is not None
                or original.app_effect_inference is not None
            ):
                return False
        revision = self._scope.runtime_revision()
        guard = self._scope.physical_guard(versions, revision)
        released = guard(
            partial(
                control.devices.release_device_fence,
                lease,
                source_revisions=versions,
                runtime_revision=revision,
                proven_only=bound,
            )
        )
        if released:
            if lease.fenced:
                self._resources.notify_settled((self.root_run_id,))
            self._resources.publish_status(device_id)
        return released

    def unsafe_device_ids(self) -> tuple[str, ...]:
        """Project fences and original unresolved device calls from Control."""
        control = self._scope.control
        active = {item.request.device_id for item in control.calls.invocations(self.run_id)}
        return tuple(
            device_id
            for device_id in self._profiles_by_device_id
            if (lease := control.devices.device_snapshot(device_id)) is not None
            and lease.run_id == self.root_run_id
            and (lease.fenced or device_id in active)
        )

    def owns_device_binding(self, device_id: str) -> bool:
        """Inspect the original root binding and this view's fixed grants."""
        return self._selected(device_id)

    def prepare_operation_settlement(
        self,
        record: OperationRecord,
        *,
        state_revision: int,
    ) -> Callable[[], None]:
        """Return telemetry publication after canonical acceptance, retaining no copy."""
        if state_revision < 0 or isinstance(state_revision, bool):
            raise ValueError("Invalid committed revision.")
        device_id = record.ref.device_id
        if device_id is None or device_id not in self._profiles_by_device_id:
            raise RuntimeContractError(
                "device.operation.invalid_projection", "Foreign device record."
            )
        return partial(self._resources.publish_status, device_id)

    def settle_operation(self, record: OperationRecord, *, state_revision: int) -> None:
        """Publish availability after the coordinator settles the original call."""
        self.prepare_operation_settlement(record, state_revision=state_revision)()

    def freeze_execution(self, generation: int) -> tuple[OperationRecord, ...]:
        """Observe the original cutoff and read its canonical operation identities."""
        snapshot = self._scope.control.snapshot(self.run_id)
        if generation != snapshot.generation or not snapshot.blocked:
            raise RuntimeContractError(
                "runtime.recovery.generation_conflict", "Cutoff must precede evidence reads."
            )
        return self.device_operation_records()

    def resume_execution(self, generation: int) -> bool:
        """Release only the original recovery cutoff with current fact evidence."""
        versions = self._scope.source_revisions(self.root_run_id)
        guard = self._scope.physical_guard(versions, None)
        return guard(
            partial(
                self._scope.control.release_scope,
                self.run_id,
                generation=generation,
                source_revisions=versions,
            )
        )

    def execution_allowed(self) -> bool:
        """Read current scope permission without granting a new dispatch."""
        return not self._scope.control.snapshot(self.run_id).blocked

    def read_device_operations(
        self,
        run_id: str,
        operation_ids: tuple[str, ...],
    ) -> tuple[OperationRecord, ...]:
        """Read selected original identities from canonical storage only."""
        if not self._scope.control.is_in_scope(run_id, self.run_id):
            raise RuntimeContractError("device.scope.run_mismatch", "Foreign operation scope.")
        if not operation_ids:
            return ()
        batch_reader = getattr(self._scope, "read_operations_batch", None)
        if batch_reader is not None and len(operation_ids) > 1:
            loaded = batch_reader(run_id, operation_ids)
            return tuple(
                record
                for operation_id in operation_ids
                if (record := loaded.get(operation_id)) is not None
                and record.ref.device_id in self._profiles_by_device_id
            )
        return tuple(
            record
            for operation_id in operation_ids
            if (record := self._scope.read_operation(run_id, operation_id)) is not None
            and record.ref.device_id in self._profiles_by_device_id
        )

    def device_operation_records(self) -> tuple[OperationRecord, ...]:
        """Read unresolved original physical responsibilities without copying history."""
        records = []
        seen: set[tuple[str, str]] = set()
        for original in self._scope.control.calls.invocations(self.run_id):
            request = original.request
            if request.device_id is None or request.operation_id is None:
                continue
            key = request.run_id, request.operation_id
            if key in seen:
                continue
            seen.add(key)
            record = self._scope.read_operation(*key)
            if record is not None:
                records.append(record)
        return tuple(records)

    def _release_run_scope(self, run_id: str) -> None:
        control = self._scope.control
        snapshot = control.snapshot(run_id)
        versions = self._scope.source_revisions(run_id)
        guard = self._scope.physical_guard(versions, None)
        guard(
            partial(
                control.devices.release_device_branch,
                run_id,
                generation=snapshot.generation,
                source_revisions=versions,
            )
        )


def release_run_device_scope(bridge: RuntimeDeviceBridge | None, run_id: str) -> None:
    """Release a completed child branch through the single local owner."""
    if isinstance(bridge, RunScopedDeviceBridge):
        bridge._release_run_scope(run_id)


def executable_device_ids_from_profiles(
    *,
    device_profiles: tuple[DeviceProfile, ...],
    device_grants: tuple[DeviceCapabilityGrant, ...] | None = None,
) -> tuple[str, ...]:
    """List configured device IDs filtered by grants, without asserting readiness or ownership."""
    allowed = None if device_grants is None else {item.device_id for item in device_grants}
    return tuple(
        instance.device_id
        for profile in device_profiles
        for instance in profile.topology.instances
        if allowed is None or instance.device_id in allowed
    )
