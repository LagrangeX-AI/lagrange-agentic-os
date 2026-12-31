"""Construction helpers shared by the AgentRuntime facade.

These resolve one Runtime's fixed inputs before any Run exists: the single
execution profile, the extension registry, the world-state service, and the
settlement of a creation that failed before devices were reached.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from threading import Lock
from typing import TYPE_CHECKING, cast

from opentelemetry.sdk.trace import TracerProvider

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.device_api.execution import DeviceProfile
from lagrange_os.extensions.contracts import ExtensionBundle, RuntimeExtensionSnapshot
from lagrange_os.extensions.hooks import Hook
from lagrange_os.runtime.composition.device_bootstrap import (
    bootstrap_device_integrations,
    validate_device_catalogue,
)
from lagrange_os.runtime.composition.service_bootstrap import (
    bootstrap_runtime_services,
    create_runtime_extension,
)
from lagrange_os.runtime.contracts.close_report import RuntimeCloseReport
from lagrange_os.runtime.contracts.errors import RuntimeContractError, RuntimeCreationError
from lagrange_os.runtime.contracts.scene import RuntimeServiceContext
from lagrange_os.runtime.devices.device_resources import (
    DeviceStageBudget,
    RuntimeDeviceResources,
)
from lagrange_os.runtime.execution_records.delivery import RuntimeExecutionReportDelivery
from lagrange_os.runtime.execution_records.runtime_registration import (
    initialize_runtime_registration,
)
from lagrange_os.runtime.extensions import InMemoryExtensionRegistry
from lagrange_os.runtime.extensions.interfaces import RuntimeExtensionDeps
from lagrange_os.runtime.external_calls import ExternalCallFailed
from lagrange_os.runtime.runs.runtime_state import persist_runtime_snapshot
from lagrange_os.runtime.runs.state.port import RunStatePortImpl
from lagrange_os.runtime.storage import contracts as storage
from lagrange_os.runtime.world_state.device_status import DeviceRuntimeStatusReporter
from lagrange_os.runtime.world_state.device_view import SceneDeviceProjection
from lagrange_os.runtime.world_state.observation_delivery import RuntimeObservationDelivery

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


_LOGGER = get_structured_logger(__name__)


def _extension_registry_from_bundles(
    extension_bundles: tuple[ExtensionBundle, ...],
) -> InMemoryExtensionRegistry:
    registry = InMemoryExtensionRegistry()
    for bundle in extension_bundles:
        registry.register_bundle(bundle)
    return registry


def _creation_error(exc: Exception) -> StructuredError:
    """Classify a creation failure without exporting third-party text.

    A ``RuntimeContractError`` reaching here is OS-authored: every
    deployment-supplied call is contained by ``external_call`` at its boundary,
    so a factory or provider raising the public contract error arrives as an
    ``ExternalCallFailed`` instead of borrowing OS trust. Its text describes
    which input was wrong, which the caller needs to fix its composition.

    Nothing of a contained failure reaches the log either, not even a traceback:
    a structured log can be shipped off the node, so the classification and the
    exception type are all a reader gets.
    """

    if isinstance(exc, ExternalCallFailed):
        _LOGGER.warning(
            "A deployment-supplied call failed during Runtime creation.",
            extra=structured_log_extra(error_code=exc.code, exception_type=exc.origin_type),
        )
        return StructuredError(
            code=exc.code,
            message=exc.neutral_message,
            retryable=exc.retryable,
            source="runtime",
            details={"exception_type": exc.origin_type},
        )
    if isinstance(exc, RuntimeContractError):
        return StructuredError(
            code=exc.code,
            message=str(exc) or "Runtime core creation failed.",
            source="runtime",
            details={"exception_type": type(exc).__name__},
        )
    _LOGGER.warning(
        "Runtime core creation failed.",
        extra=structured_log_extra(
            error_code="runtime.create.core_failed",
            exception_type=type(exc).__name__,
        ),
    )
    return StructuredError(
        code="runtime.create.core_failed",
        message="Runtime core creation failed.",
        source="runtime",
        details={"exception_type": type(exc).__name__},
    )


def _creation_failure(
    runtime_instance_id: str,
    exc: BaseException,
    *,
    cleanup_report: RuntimeCloseReport,
    cleanup: Callable[[], RuntimeCloseReport] | None = None,
    cleanup_progress: Callable[[], RuntimeCloseReport | None] | None = None,
    cleanup_subscribe: Callable[[Callable[[], None]], Callable[[], None]] | None = None,
    extension_snapshot: RuntimeExtensionSnapshot | None = None,
) -> BaseException:
    """Wrap a creation failure so the caller can settle it without internals.

    The report is supplied by the caller because only it knows what was actually
    built and released. Claiming a complete cleanup unconditionally would tell
    the caller there is no duty left while threads and connections are still
    open - and a caller that believes it has nothing to settle never looks.
    """

    if isinstance(exc, RuntimeCreationError):
        return exc
    if not isinstance(exc, Exception):
        # Process-level failures are not device or configuration faults and must
        # not be repackaged as a settled creation attempt.
        return exc
    error = _creation_error(exc)
    return RuntimeCreationError(
        error.code,
        error.message,
        runtime_instance_id=runtime_instance_id,
        error=error,
        cleanup_report=replace(cleanup_report, error=cleanup_report.error or error),
        cleanup=cleanup,
        cleanup_progress=cleanup_progress,
        cleanup_subscribe=cleanup_subscribe,
        extension_snapshot=extension_snapshot,
    )


def initialize_runtime_core(
    runtime: AgentRuntime,
    trace_provider: TracerProvider | None,
    max_run_workers: int,
) -> bool:
    """Open/adopt storage before business factories; the facade then creates execution workers.

    Trace ownership stays with the already-created diagnostics adapter. Dispatcher,
    recovery workers, physical device initialization and ready publication follow
    this function in the facade, after the original storage adoption is confirmed.
    """
    runtime._runtime_commit_io = Lock()
    runtime._runtime_commit_active = False
    runtime._pending_runtime_commit = None
    runtime._storage_revision = None
    context = RuntimeServiceContext(runtime._scene_scope, runtime.runtime_instance_id)
    owner = runtime._runtime_resource_owner
    resources = runtime._extension_resources
    selected_storage = tuple(
        item for item in runtime._resolved_extensions if item.registered.manifest.type == "storage"
    )
    if len(selected_storage) != 1:
        raise RuntimeContractError(
            "runtime.extension.required_missing", "Exactly one storage provider must be selected."
        )
    item = selected_storage[0]
    runtime._storage_extension_id = item.registered.manifest.id
    created = create_runtime_extension(
        item,
        context=context,
        resources=resources,
        owner=owner,
        dependency_resource_ids=(),
        on_creating=runtime._runtime_extension_creating,
        on_created=runtime._runtime_extension_created,
        protocol=storage.StorageView,
        timeout_s=runtime._scene_profile.call_timeout_s,
    )
    runtime._storage = cast(storage.StorageView, created)
    resource_ids = resources.resource_ids(owner, runtime._storage_extension_id)
    if len(resource_ids) != 1:
        raise RuntimeContractError(
            "runtime.storage.resource_invalid",
            "Storage must transfer exactly one owned view resource.",
        )
    runtime._storage_resource_id = resource_ids[0]
    original = persist_runtime_snapshot(runtime)
    receivers = tuple(
        item.registered.manifest.id
        for item in runtime._resolved_extensions
        if item.registered.manifest.type == "execution_records"
    )

    def cleanup_ready(run_id: str) -> None:
        from lagrange_os.runtime.runs.cleanup import resume_run_cleanup

        if run_id == runtime.runtime_instance_id:
            resume_run_cleanup(runtime, run_id)
            return
        local = runtime._control.find_snapshot(run_id)
        if local is None:
            return
        if local.cleanup_settled:
            runtime._work.submit("cleanup", run_id)
        else:
            resume_run_cleanup(runtime, run_id)

    from lagrange_os.runtime.operations.status_updates import publish_received_commit
    from lagrange_os.runtime.runs.work_notifications import input_settled

    def schedule_peer_input(run_id: str) -> None:
        runtime._dispatcher.schedule(run_id)

    def cache_committed_originals(originals: tuple[storage.OriginalRecord, ...]) -> None:
        delivery = getattr(runtime, "_execution_report_delivery", None)
        if delivery is not None:
            delivery.cache_originals(originals)

    runtime._state_port = RunStatePortImpl(
        runtime._storage,
        runtime.runtime_instance_id,
        runtime._control,
        storage_resource_id=runtime._storage_resource_id,
        diagnostics=runtime._diagnostics,
        record_receivers=receivers,
        call_timeout_s=runtime._scene_profile.call_timeout_s,
        report_timeout_s=runtime._scene_profile.recovery_timeout_s,
        report_attempt_limit=runtime._scene_profile.max_control_calls,
        on_outbox_ready=lambda: runtime._run_message_pump.notify(),
        on_inbox_commit=lambda mutation: publish_received_commit(runtime, mutation, inbox=True),
        on_reports_ready=lambda run_id: runtime._execution_report_delivery.notify(run_id),
        on_peer_input=schedule_peer_input,
        on_cleanup_ready=cleanup_ready,
        on_input_settled=lambda run_id: input_settled(runtime, run_id),
        on_originals_committed=cache_committed_originals,
    )

    def created_provider(extension_id: str) -> None:
        runtime._runtime_extension_created(extension_id)
        if original is None:
            persist_runtime_snapshot(runtime)

    services = bootstrap_runtime_services(
        resolved=runtime._resolved_extensions,
        context=context,
        resources=resources,
        owner=owner,
        storage_resource_id=runtime._storage_resource_id,
        timeout_s=runtime._scene_profile.call_timeout_s,
        on_creating=runtime._runtime_extension_creating,
        on_created=created_provider,
    )
    if runtime._hooks is not None:
        for item in runtime._resolved_extensions:
            manifest = item.registered.manifest
            if manifest.type == "hook":
                runtime._hooks.instances[manifest.id] = cast(
                    Hook,
                    create_runtime_extension(
                        item,
                        context=context,
                        resources=resources,
                        owner=owner,
                        dependency_resource_ids=(runtime._storage_resource_id,),
                        on_creating=runtime._runtime_extension_creating,
                        on_created=created_provider,
                        hook_control=runtime._hooks.controls[manifest.id],
                        protocol=Hook,
                        timeout_s=runtime._scene_profile.call_timeout_s,
                    ),
                )
    runtime._world_state_service = services.world_state
    runtime._execution_records = services.execution_records
    runtime._execution_report_delivery = RuntimeExecutionReportDelivery(runtime)
    initialize_runtime_registration(runtime, context, receivers[0], original)
    runtime._device_profiles_by_extension_id = _construct_devices(
        runtime, context, created_provider
    )
    runtime._observation_delivery = _create_observation_delivery(runtime)
    runtime._device_status_reporter = DeviceRuntimeStatusReporter(
        delivery=runtime._observation_delivery,
        scene=runtime._scene_scope,
        runtime_instance_id=runtime.runtime_instance_id,
        bindings=runtime._observation_bindings,
    )
    resources.adopt_owned(
        owner,
        "runtime.core",
        "status_reporter",
        lambda *, timeout_s: runtime._device_status_reporter.stop(timeout_s),
    )
    from lagrange_os.runtime.recovery.fences import prepare_reconnect

    runtime._device_resources = RuntimeDeviceResources(
        runtime._device_profiles_by_extension_id.values(),
        runtime_instance_id=runtime.runtime_instance_id,
        observation_delivery=runtime._observation_delivery,
        scene=runtime._scene_scope,
        observation_bindings=runtime._observation_bindings,
        status_reporter=runtime._device_status_reporter,
        control=runtime._control,
        budget=DeviceStageBudget(),
        prepare_reconnect=lambda device_id, revision: prepare_reconnect(
            runtime, device_id, revision
        ),
        on_settled=lambda run_ids: runtime._notify_resource_settled(run_ids),
    )
    runtime._device_projection = SceneDeviceProjection(
        catalogue=validate_device_catalogue(runtime._device_profiles_by_extension_id),
        scene_id=runtime._scene_scope.scene_id,
        scene_epoch=runtime._scene_scope.scene_epoch,
        fixed_map=runtime._world_map,
    )
    return original is not None


def _create_observation_delivery(runtime: AgentRuntime) -> RuntimeObservationDelivery:
    def observations_drained() -> None:
        try:
            runtime._notify_resource_settled()
        except RuntimeError:
            # Another cleanup pass may already have finished and sealed its workers.
            progress = runtime.close_progress()
            if progress is None or not progress.complete:
                raise

    return RuntimeObservationDelivery(
        runtime._world_state_service,
        runtime_is_bound=lambda: runtime.runtime_registration_result.status == "confirmed",
        call_timeout_s=runtime._scene_profile.call_timeout_s,
        on_drained=observations_drained,
    )


def _construct_devices(
    runtime: AgentRuntime,
    context: RuntimeServiceContext,
    on_created: Callable[[str], None],
) -> dict[str, DeviceProfile]:
    """Wrap every actual device factory in its own original construction reservation."""
    resources = runtime._extension_resources
    owner = runtime._runtime_resource_owner
    profiles: dict[str, DeviceProfile] = {}
    for item in runtime._resolved_extensions:
        if item.registered.manifest.type != "device_integration":
            continue
        extension_id = item.registered.manifest.id
        ticket = resources.begin(
            owner,
            f"{runtime.runtime_instance_id}:factory:{extension_id}",
            resource_ids=(runtime._storage_resource_id,),
        )
        succeeded = False
        try:
            resources.enter(ticket)
            profiles.update(
                bootstrap_device_integrations(
                    resolved=(item,),
                    anomaly_callback=runtime.report_anomaly,
                    deps_factory=lambda selected: RuntimeExtensionDeps(
                        selected.config,
                        context,
                        resources.registrar(
                            owner, selected.registered.manifest.id, construction=ticket
                        ),
                        timeout_s=runtime._scene_profile.call_timeout_s,
                    ),
                    on_creating=runtime._runtime_extension_creating,
                    on_created=on_created,
                )
            )
            resources.publish(ticket)
            succeeded = True
        finally:
            result = resources.finish(ticket)
            if succeeded and not result.publish:
                raise RuntimeContractError(
                    "runtime.extension.resource_registration_closed",
                    "Device factory returned after publication was sealed.",
                )
    validate_device_catalogue(profiles)
    return profiles
