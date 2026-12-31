"""Assemble Harness interfaces under the original Run construction responsibility."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Generic, TypeVar, cast

from lagrange_os.device_api.execution import DeviceProfile
from lagrange_os.extensions.contracts import ExtensionType
from lagrange_os.extensions.interfaces import ExtensionResourceOwner
from lagrange_os.harness.devices.interfaces import RuntimeDeviceBridge
from lagrange_os.harness.evaluation.contracts import Evaluator, EvaluatorBinding
from lagrange_os.harness.evaluation.runner import validate_evaluators_bounded
from lagrange_os.harness.extensions.interfaces import ExtensionDeps
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.orchestration.sub_agents import DelegateRequest, SubAgentRegistry
from lagrange_os.harness.session.run import RunSpec
from lagrange_os.harness.tools.interfaces import ToolRegistry
from lagrange_os.runtime.composition._composition_contracts import (
    HarnessComponents,
    _CreatedExtensions,
    _DeviceComposition,
    _EffectiveExtensions,
    _RunCompositionScope,
)
from lagrange_os.runtime.composition._extension_selection import (
    _effective_extensions,
    _select_agent_loop,
    _selected_extension_ids,
    _validate_child_source,
)
from lagrange_os.runtime.composition.extension_validation import validate_created_extension
from lagrange_os.runtime.composition.proposal_feedback import ScopedProposalFeedbackReader
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.devices._device_scope import _RunDeviceScope
from lagrange_os.runtime.devices.device_bridge import (
    RunScopedDeviceBridge,
    executable_device_ids_from_profiles,
)
from lagrange_os.runtime.devices.device_operation_context import create_device_operation_context
from lagrange_os.runtime.devices.device_resources import RuntimeDeviceResources
from lagrange_os.runtime.extensions import ExtensionActivationPlan
from lagrange_os.runtime.extensions.activator import ResolvedExtension
from lagrange_os.runtime.extensions.policies import extension_lifecycle
from lagrange_os.runtime.extensions.resources import _ExtensionResources
from lagrange_os.runtime.external_calls import external_call
from lagrange_os.runtime.world_state import RuntimeWorldStateReader, SceneDeviceProjection
from lagrange_os.world_state import ObservationSinkFactory, WorldStateService

T = TypeVar("T")


@dataclass(frozen=True)
class TupleRegistry(Generic[T]):
    """Immutable activated interface registry."""

    items: tuple[T, ...] = ()

    def list(self) -> tuple[T, ...]:
        """Return only the configured interfaces in their activation order."""
        return self.items


class CompositionRoot:
    """Compose only actual provider interfaces, canonical fact ports and notifications."""

    def __init__(
        self,
        *,
        diagnostics: RuntimeDiagnostics,
        device_resources: RuntimeDeviceResources,
        device_projection: SceneDeviceProjection,
        observation_sink_factory: ObservationSinkFactory,
        extension_resources: _ExtensionResources,
    ) -> None:
        self.observation_sink_factory = observation_sink_factory
        self.device_resources = device_resources
        self.device_projection = device_projection
        self.diagnostics = diagnostics
        self.extension_resources = extension_resources

    def create(
        self,
        *,
        plan: ExtensionActivationPlan,
        world_state_service: WorldStateService,
        run_spec: RunSpec,
        device_profiles_by_extension_id: Mapping[str, DeviceProfile],
        create_child_run: Callable[[DelegateRequest], str],
        scope: _RunCompositionScope,
    ) -> HarnessComponents:
        """Build within the caller's active factory; the caller finishes its actual thread."""
        if scope.construction.run_id != plan.run_id:
            raise ValueError("Composition requires the original Run construction identity.")
        self.extension_resources.publish(scope.construction)
        created = self._create_extensions(plan, device_profiles_by_extension_id, scope)
        device = self._compose_device_scope(plan, created, scope)
        effective = _effective_extensions(
            plan,
            created,
            device.grants,
            scope,
            _select_agent_loop(created, scope.agent_loop),
        )
        bindings = tuple(
            EvaluatorBinding(
                entry.id, entry.version, entry.config_hash, cast(Evaluator, created.by_id[entry.id])
            )
            for entry in effective.snapshot.entries
            if entry.type == "evaluator"
        )
        with external_call("runtime.extension.provider_create_failed"):
            bindings = validate_evaluators_bounded(
                run_spec.outcome_criteria,
                bindings,
                timeout_s=plan.profile.evaluator_timeout_s,
                invocation_scope=scope.resource_scope,
            )
        components = self._assemble_components(
            world_state_service,
            create_child_run,
            scope,
            effective,
            device,
            bindings,
            plan.profile.evaluator_timeout_s,
        )
        self.extension_resources.publish(scope.construction)
        return components

    def _create_extensions(
        self,
        plan: ExtensionActivationPlan,
        device_profiles_by_extension_id: Mapping[str, DeviceProfile],
        scope: _RunCompositionScope,
    ) -> _CreatedExtensions:
        instances: dict[ExtensionType, list[object]] = {}
        created_by_id: dict[str, object] = {}
        profiles: list[DeviceProfile] = []
        selected = _selected_extension_ids(plan, scope)
        for item in plan.resolved_extensions:
            manifest = item.registered.manifest
            if manifest.id not in selected or (
                extension_lifecycle(manifest.type) == "runtime"
                and manifest.type != "device_integration"
            ):
                continue
            created: object
            if manifest.type == "device_integration":
                created = device_profiles_by_extension_id.get(manifest.id)
                if created is None:
                    raise RuntimeContractError(
                        "runtime.extension.required_missing",
                        "Selected device profile is unavailable.",
                    )
                profiles.append(created)
            else:
                created = self._create_extension(item, plan.run_id, scope)
                instances.setdefault(manifest.type, []).append(created)
            created_by_id[manifest.id] = created
        return _CreatedExtensions(
            {kind: tuple(values) for kind, values in instances.items()},
            created_by_id,
            tuple(profiles),
        )

    def _create_extension(
        self,
        item: ResolvedExtension,
        run_id: str,
        scope: _RunCompositionScope,
    ) -> object:
        manifest = item.registered.manifest
        self.extension_resources.publish(scope.construction)
        deps = ExtensionDeps(
            config=item.config,
            resources=self.extension_resources.registrar(
                ExtensionResourceOwner("run", run_id),
                manifest.id,
                construction=scope.construction,
            ),
            run_id=run_id,
            proposal_feedback=(
                ScopedProposalFeedbackReader(scope.state_port, run_id)
                if manifest.type == "agent_loop"
                and "proposal_feedback" in manifest.required_runtime_capabilities
                else None
            ),
        )
        with external_call("runtime.extension.provider_create_failed"):
            created = item.registered.provider.create(deps)
        validate_created_extension(manifest.type, created)
        _validate_child_source(manifest.id, manifest.type, created, scope)
        self.extension_resources.publish(scope.construction)
        return created

    def _compose_device_scope(
        self,
        plan: ExtensionActivationPlan,
        created: _CreatedExtensions,
        scope: _RunCompositionScope,
    ) -> _DeviceComposition:
        grants = scope.device_grants or ()
        if scope.is_child and grants and scope.parent_device_bridge is None:
            raise RuntimeContractError(
                "runtime.device.parent_scope_missing",
                "Child grants require their original parent bridge.",
            )
        root_id = scope.owning_root_run_id or plan.run_id
        bridge = _scoped_device_bridge(
            self.device_resources,
            created.device_profiles,
            self.diagnostics,
            plan.run_id,
            root_id,
            scope,
        )
        return _DeviceComposition(
            plan.run_id,
            root_id,
            grants,
            bridge,
            executable_device_ids_from_profiles(
                device_profiles=created.device_profiles,
                device_grants=grants if scope.is_child else None,
            ),
        )

    def _assemble_components(
        self,
        world_state_service: WorldStateService,
        create_child_run: Callable[[DelegateRequest], str],
        scope: _RunCompositionScope,
        effective: _EffectiveExtensions,
        device: _DeviceComposition,
        evaluator_bindings: tuple[EvaluatorBinding, ...],
        evaluator_timeout_s: float,
    ) -> HarnessComponents:
        return HarnessComponents(
            agent_loop=effective.agent_loop,
            state_port=scope.state_port,
            execution_scope=scope.execution_scope,
            dispatch_scope=scope.dispatch_scope,
            computation_scope=scope.computation_scope,
            planning_scope=scope.planning_scope,
            checkpoint_gate=scope.checkpoint_gate,
            resource_scope=scope.resource_scope,
            observation_scope=scope.observation_scope,
            terminal_read_scope=scope.terminal_read_scope,
            world_state_scope=scope.world_state_scope,
            can_dispatch=scope.can_dispatch,
            control_operation=scope.control_operation,
            sync_wake=scope.sync_wake,
            sub_agent_registry=cast(SubAgentRegistry, TupleRegistry(effective.sub_agents)),
            sub_agent_source_extension_ids=effective.sub_agent_source_ids,
            tool_source_extension_ids=effective.tool_source_ids,
            create_child_run=create_child_run,
            tool_registry=cast(ToolRegistry, TupleRegistry(effective.tools)),
            guardrail_policies=effective.guardrail_policies,
            human_task_provider=effective.human_task_provider,
            diagnostics=self.diagnostics,
            executable_device_ids=device.executable_device_ids,
            runtime_device_bridge=device.bridge,
            extension_snapshot=effective.snapshot,
            world_state_reader=RuntimeWorldStateReader(
                world_state_service, projection=self.device_projection
            ),
            create_observation_sink=self.observation_sink_factory,
            entity_selector=scope.entity_selector,
            evaluator_bindings=evaluator_bindings,
            evaluator_timeout_s=evaluator_timeout_s,
            notify_record_delivery=scope.notify_record_delivery,
            prepare_execution_reports=scope.prepare_execution_reports,
        )


def _scoped_device_bridge(
    resources: RuntimeDeviceResources,
    profiles: tuple[DeviceProfile, ...],
    diagnostics: RuntimeDiagnostics,
    run_id: str,
    root_run_id: str,
    scope: _RunCompositionScope,
) -> RuntimeDeviceBridge | None:
    if scope.is_child:
        return (
            None
            if scope.parent_device_bridge is None
            else scope.parent_device_bridge.scoped(
                scope.device_grants or (),
                run_id=run_id,
            )
        )
    if not profiles:
        return None
    if (
        scope.bind_device_operation is None
        or scope.accept_device_update is None
        or scope.accept_device_stop is None
        or scope.read_device_record is None
        or scope.device_operation_io_scope is None
    ):
        raise ValueError("Device execution requires canonical Operation ports.")
    io_scope = scope.device_operation_io_scope
    device_scope = _RunDeviceScope(
        control=scope.control,
        bind_operation=scope.bind_device_operation,
        accept_update=scope.accept_device_update,
        accept_stop=scope.accept_device_stop,
        read_record=scope.read_device_record,
        read_operation=scope.state_port.read_operation,
        read_operations_batch=getattr(scope.state_port, "read_operations_batch", None),
        source_revisions=scope.source_revisions,
        runtime_revision=scope.runtime_revision,
        physical_guard=scope.physical_guard,
        create_context=lambda operation, request, world_state, observations: (
            create_device_operation_context(
                operation,
                request,
                world_state,
                observations,
                scope=device_scope,
                io_scope=io_scope,
                diagnostics=diagnostics,
            )
        ),
    )
    return RunScopedDeviceBridge(
        profiles,
        resources=resources,
        root_run_id=root_run_id,
        diagnostics=diagnostics,
        shared_scope=device_scope,
    )
