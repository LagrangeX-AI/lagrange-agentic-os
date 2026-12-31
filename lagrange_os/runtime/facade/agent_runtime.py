"""Public composition and execution entry for one fixed Scene and Profile."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from logging import Logger
from threading import Lock
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from opentelemetry.sdk.trace import TracerProvider

from lagrange_os.common.logging import get_structured_logger, structured_log_extra
from lagrange_os.common.time import now_iso
from lagrange_os.device_api.execution import DeviceProfile
from lagrange_os.extensions.contracts import (
    ExtensionBundle,
    ExtensionSnapshot,
    RuntimeExtensionSnapshot,
)
from lagrange_os.extensions.interfaces import ExtensionResourceOwner
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.devices.contracts import RunDeviceView
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import OperationRecord, OperationStatusUpdate
from lagrange_os.harness.operations.effect_verification import (
    AppDeviceEffectInference,
    DeviceEffectInferenceContext,
)
from lagrange_os.harness.operations.results import OperationResultReceipt
from lagrange_os.harness.orchestration.sub_agents import DelegateRequest
from lagrange_os.harness.recovery.business import BusinessRecoveryContext
from lagrange_os.harness.recovery.contracts import (
    DeviceEffectVerificationStatus,
    RecoveryContext,
    RecoveryHumanVerification,
)
from lagrange_os.harness.session.checkpoint import Checkpoint
from lagrange_os.harness.session.decision_groups import decision_action_id
from lagrange_os.harness.session.reporting import LifecycleRecord
from lagrange_os.harness.session.run import RunHandle, RunResult, RunSpec, RunStatus
from lagrange_os.harness.session.run_state import RunState
from lagrange_os.harness.tools.device_queries import DeviceQueryContext
from lagrange_os.runtime.anomalies import AnomalyIngestOutcome, report_anomaly
from lagrange_os.runtime.anomalies.contracts import AnomalyReportResult
from lagrange_os.runtime.composition.composition_root import HarnessComponents
from lagrange_os.runtime.composition.runtime_bootstrap import (
    _creation_failure,
    _extension_registry_from_bundles,
    initialize_runtime_core,
)
from lagrange_os.runtime.composition.service_bootstrap import validate_runtime_services
from lagrange_os.runtime.contracts.close_report import RuntimeCloseReport
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.contracts.execution import (
    RuntimeRegistrationPending,
    RuntimeRegistrationResult,
)
from lagrange_os.runtime.contracts.operation_context import OperationContext
from lagrange_os.runtime.contracts.preparation import DevicePreparation, RuntimePreparation
from lagrange_os.runtime.contracts.run_control import (
    DeviceFenceForceClearReceipt,
    RootAdmission,
    RootSlotForceReleaseReceipt,
    RunCancelReceipt,
    RunProgress,
    RunResetProgress,
)
from lagrange_os.runtime.contracts.scene import RuntimeScene
from lagrange_os.runtime.control import RuntimeControl
from lagrange_os.runtime.control.work import RuntimeWorkDispatcher
from lagrange_os.runtime.execution_records.runtime_registration import resume_runtime_registration
from lagrange_os.runtime.extensions.activator import ExtensionActivator
from lagrange_os.runtime.extensions.resources import _ExtensionResources
from lagrange_os.runtime.operations.invocations import reject_waiting_reentry
from lagrange_os.runtime.operations.status_updates import (
    report_operation_status,
    resume_if_unblocked,
)
from lagrange_os.runtime.profiles.profile import RuntimeProfile
from lagrange_os.runtime.recovery.coordinator import RuntimeRecoveryCoordinator
from lagrange_os.runtime.runs.cancellation import cancel_run
from lagrange_os.runtime.runs.children import create_child_run, get_parent_run, list_child_runs
from lagrange_os.runtime.runs.cleanup import (
    advance_run_cleanup,
    commit_terminal_run,
    start_run_cleanup,
)
from lagrange_os.runtime.runs.dispatcher import RuntimeRunDispatcher, drive_run_until_yield
from lagrange_os.runtime.runs.hooks import RuntimeHooks
from lagrange_os.runtime.runs.start import (
    read_run_handle,
    resume_root_start,
    start_root_run,
)
from lagrange_os.runtime.runs.work_notifications import (
    advance_start,
    capacity_released,
    progression_released,
    worker_exited,
)
from lagrange_os.runtime.storage import contracts as storage
from lagrange_os.world_state.map import WorldMap
from lagrange_os.world_state.observation import ObservationBinding

if TYPE_CHECKING:
    from lagrange_os.runtime.contracts.execution import ExecutionRecordsService, RuntimeRegistration
    from lagrange_os.runtime.devices.device_resources import RuntimeDeviceResources
    from lagrange_os.runtime.execution_records.delivery import RuntimeExecutionReportDelivery
    from lagrange_os.runtime.runs.runtime_state import RuntimeReceiptSave, RuntimeStorageSubmission
    from lagrange_os.runtime.runs.state.port import RunStatePortImpl
    from lagrange_os.runtime.world_state.device_status import DeviceRuntimeStatusReporter
    from lagrange_os.runtime.world_state.device_view import SceneDeviceProjection
    from lagrange_os.runtime.world_state.observation_delivery import (
        PendingObservation,
        RuntimeObservationDelivery,
    )
    from lagrange_os.world_state import WorldStateService


_LOGGER = get_structured_logger(__name__)


class AgentRuntime:
    """Own local execution control; plugins own external services and canonical persistence."""

    _storage: storage.StorageView
    _storage_resource_id: str
    _storage_extension_id: str
    _runtime_commit_io: Lock
    _runtime_commit_active: bool
    _storage_revision: int | None
    _pending_runtime_commit: RuntimeStorageSubmission | None
    _state_port: RunStatePortImpl
    _world_state_service: WorldStateService
    _execution_records: ExecutionRecordsService
    _execution_report_delivery: RuntimeExecutionReportDelivery
    _runtime_registration: RuntimeRegistration
    _runtime_registration_result: RuntimeRegistrationResult
    _runtime_registration_response: RuntimeRegistrationResult | None
    _runtime_registration_save: RuntimeReceiptSave | None
    _runtime_registration_claim: storage.HandoffUpdate | None
    _dispatcher: RuntimeRunDispatcher
    _device_resources: RuntimeDeviceResources
    _device_projection: SceneDeviceProjection
    _device_profiles_by_extension_id: dict[str, DeviceProfile]
    _device_status_reporter: DeviceRuntimeStatusReporter
    _observation_delivery: RuntimeObservationDelivery

    def __init__(
        self,
        *,
        scene_scope: RuntimeScene,
        profile: RuntimeProfile,
        world_map: WorldMap | None = None,
        observation_bindings: tuple[ObservationBinding, ...] = (),
        extension_bundles: tuple[ExtensionBundle, ...] = (),
        max_run_workers: int = 4,
        trace_provider: TracerProvider | None = None,
        event_logger: Logger | None = None,
        reserved_runtime_instance_id: str | None = None,
        resuming: bool = False,
    ) -> None:
        if not isinstance(scene_scope, RuntimeScene) or not isinstance(profile, RuntimeProfile):
            raise RuntimeContractError(
                "runtime.invalid_config", "RuntimeScene and immutable RuntimeProfile are required."
            )
        if world_map is not None and not isinstance(world_map, WorldMap):
            raise RuntimeContractError(
                "runtime.scene.invalid_map", "Runtime map must be a validated WorldMap."
            )
        self._observation_bindings = tuple(observation_bindings)
        if any(not isinstance(item, ObservationBinding) for item in self._observation_bindings):
            raise TypeError("observation_bindings must contain ObservationBinding values.")
        keys = tuple((item.device_id, item.source) for item in self._observation_bindings)
        if len(set(keys)) != len(keys):
            raise ValueError("Observation bindings repeat a device/source pair.")
        self._scene_scope, self._world_map, self._scene_profile = scene_scope, world_map, profile
        if reserved_runtime_instance_id is not None and (
            not reserved_runtime_instance_id.startswith("rt_")
            or len(reserved_runtime_instance_id) != 35
            or set(reserved_runtime_instance_id[3:]) - set("0123456789abcdef")
        ):
            raise ValueError("Expected an original reserved Runtime ID.")
        self._runtime_instance_id = reserved_runtime_instance_id or self.reserve_runtime_id()
        self._control = RuntimeControl(self._runtime_instance_id)
        self._hooks = RuntimeHooks(self) if profile.active_extension_ids.get("hook") else None
        self._close_progress_lock = Lock()
        self._close_progress_callbacks: dict[object, Callable[[], None]] = {}
        self._registry = _extension_registry_from_bundles(extension_bundles)
        self._extension_activator = ExtensionActivator(self._registry)
        self._resolved_extensions = self._extension_activator.resolve(profile)
        validate_runtime_services(self._resolved_extensions)
        self._created_runtime_extension_ids: set[str] = set()
        self._creating_runtime_extension_id: str | None = None
        self._initial_runtime_snapshot = self._extension_activator.runtime_snapshot(
            runtime_instance_id=self.runtime_instance_id,
            profile=profile,
            resolved=self._resolved_extensions,
            created_ids=frozenset(),
        )
        self._components: dict[str, HarnessComponents] = {}
        self._runtime_resource_owner = ExtensionResourceOwner("runtime", self.runtime_instance_id)
        self._extension_resources = _ExtensionResources(
            self._control, self.runtime_instance_id, call_timeout_s=profile.call_timeout_s
        )
        self._diagnostics = RuntimeDiagnostics(
            trace_provider, event_logger=event_logger, app_id=scene_scope.app_id
        )
        self._anomaly_ingress_ready = False
        self._recovery = RuntimeRecoveryCoordinator(self)
        self._work = RuntimeWorkDispatcher(
            self._control.work,
            {
                "cleanup": partial(advance_run_cleanup, self),
                "recovery": self._recovery.advance,
                "delivery": lambda scope: self._execution_report_delivery.advance(scope),
                "start": partial(advance_start, self),
            },
            on_capacity_released=partial(capacity_released, self),
            on_worker_exit=partial(worker_exited, self),
            on_work_settled=self._notify_close_progress,
        )
        self._initialize_services(trace_provider, max_run_workers, resuming)

    def _initialize_services(
        self, trace_provider: TracerProvider | None, max_run_workers: int, resuming: bool
    ) -> None:
        try:
            with self._diagnostics.stage(None, "runtime.initialize"):
                self._restored = initialize_runtime_core(self, trace_provider, max_run_workers)
            self._dispatcher = RuntimeRunDispatcher(
                self._control,
                max_workers=max_run_workers,
                advance_run=partial(drive_run_until_yield, self),
                require_run_handle=self._require_run,
                on_progression_released=partial(progression_released, self),
            )
            from lagrange_os.runtime.runs._anomaly_write import consume_anomaly
            from lagrange_os.runtime.runs.message_pump import RunMessagePump
            from lagrange_os.runtime.runs.spawn import dispatch_spawn

            self._run_message_pump = RunMessagePump(
                self._state_port,
                on_drained=lambda: self._work.submit("cleanup", self.runtime_instance_id),
                on_spawn=partial(dispatch_spawn, self),
                apply_anomaly=partial(consume_anomaly, self),
                on_anomaly=self._recovery.ingest,
            )
            self._run_message_pump.start()
            self._anomaly_ingress_ready = True
            with self._diagnostics.stage(None, "device.initialize"):
                self._device_resources.initialize()
            if self._restored:
                self._execution_report_delivery.notify()
                return
            self._execution_report_delivery.store_runtime_record(
                LifecycleRecord(
                    record_id=f"{self.runtime_instance_id}:ready",
                    runtime_instance_id=self.runtime_instance_id,
                    run_id=None,
                    phase="ready",
                    source_sequence=1,
                    created_at=now_iso(),
                    facts={"core_ready": True},
                )
            )
        except BaseException as error:
            self._control.cutoff(
                kind="close",
                reason="Runtime creation failed",
                close_scope="local" if resuming else "scene",
            )
            raise _creation_failure(
                self.runtime_instance_id,
                error,
                cleanup_report=self.close(),
                cleanup=self.close,
                cleanup_progress=self.close_progress,
                cleanup_subscribe=self.subscribe_close_progress,
                extension_snapshot=self.runtime_extension_snapshot(),
            ) from error

    def _runtime_extension_creating(self, extension_id: str) -> None:
        self._creating_runtime_extension_id = extension_id

    def _runtime_extension_created(self, extension_id: str) -> None:
        self._created_runtime_extension_ids.add(extension_id)
        self._creating_runtime_extension_id = None

    def _notify_resource_settled(self, reporter_run_ids: tuple[str, ...] = ()) -> None:
        for run_id in reporter_run_ids:
            if self._control.find_snapshot(run_id) is not None:
                start_run_cleanup(self, run_id)
        if self._control.is_closing:
            self._work.submit("cleanup", self.runtime_instance_id)

    @classmethod
    def create(
        cls,
        *,
        scene_scope: RuntimeScene,
        profile: RuntimeProfile,
        world_map: WorldMap | None = None,
        observation_bindings: tuple[ObservationBinding, ...] = (),
        extension_bundles: tuple[ExtensionBundle, ...] = (),
        max_run_workers: int = 4,
        trace_provider: TracerProvider | None = None,
        event_logger: Logger | None = None,
        reserved_runtime_instance_id: str | None = None,
        resuming: bool = False,
    ) -> AgentRuntime:
        """Construct the core and attempt selected devices with their original resource owners."""
        return cls(
            scene_scope=scene_scope,
            profile=profile,
            world_map=world_map,
            observation_bindings=observation_bindings,
            extension_bundles=extension_bundles,
            max_run_workers=max_run_workers,
            trace_provider=trace_provider,
            event_logger=event_logger,
            reserved_runtime_instance_id=reserved_runtime_instance_id,
            resuming=resuming,
        )

    @staticmethod
    def reserve_runtime_id() -> str:
        """Allocate a fresh identity to persist before handing the original Open to its factory."""
        return f"rt_{uuid4().hex}"

    @property
    def scene_scope(self) -> RuntimeScene:
        """The immutable Scene epoch served by this Runtime."""
        return self._scene_scope

    @property
    def runtime_instance_id(self) -> str:
        """The OS-generated original process execution identity."""
        return self._runtime_instance_id

    @property
    def scene_profile_name(self) -> str:
        """The trusted profile fixed at Runtime construction."""
        return self._scene_profile.name

    def runtime_extension_snapshot(self) -> RuntimeExtensionSnapshot:
        """Project actual Runtime construction, including a failure before any Run exists."""
        snapshot = self._extension_activator.runtime_snapshot(
            runtime_instance_id=self.runtime_instance_id,
            profile=self._scene_profile,
            resolved=self._resolved_extensions,
            created_ids=frozenset(self._created_runtime_extension_ids),
            failed_id=self._creating_runtime_extension_id if self._control.is_closing else None,
        )
        return replace(snapshot, created_at=self._initial_runtime_snapshot.created_at)

    @property
    def runtime_registration_result(self) -> RuntimeRegistrationResult:
        """Read the last original external binding result; this is separate from local readiness."""
        return self._runtime_registration_result

    def ensure_runtime_registered(self) -> RuntimeRegistrationResult:
        """Resolve the same registration identity and its canonical ACK before ordinary
        admission.
        """
        result = resume_runtime_registration(self)
        if result.status == "rejected":
            raise RuntimeContractError(
                "runtime.registration.rejected", "Original Runtime registration was rejected."
            )
        if result.status != "confirmed":
            raise RuntimeRegistrationPending(
                runtime_instance_id=self.runtime_instance_id, request_id=result.request_id
            )
        self._observation_delivery.retry_pending()
        return result

    def observation_backlog(self) -> tuple[PendingObservation, ...]:
        """Inspect unsettled original observations on this Runtime without issuing retries."""
        return self._observation_delivery.backlog()

    def publish_device_statuses(self) -> None:
        """Re-sample current local device runtime facts without altering ownership or retries."""
        if not self._control.is_closing:
            self._device_resources.publish_all_statuses()

    def preparation_status(self) -> RuntimePreparation:
        """Expose actual selected-device initialization evidence for App readiness decisions."""
        devices = tuple(
            DevicePreparation(
                fact.device_id,
                "initializing"
                if fact.initialization_state == "pending"
                else fact.initialization_state,
                fact.pending_initialization,
                fact.error,
            )
            for fact in self._device_resources.all_facts()
        )
        required = {
            item.registered.manifest.id
            for item in self._resolved_extensions
            if item.registered.manifest.type
            in {"storage", "world_state", "execution_records", "device_integration"}
        }
        core_ready = (
            required <= self._created_runtime_extension_ids
            and hasattr(self, "_dispatcher")
            and self._pending_runtime_commit is None
            and not self._control.is_closing
        )
        return RuntimePreparation(
            self.runtime_instance_id,
            core_ready,
            self._runtime_registration_result.status == "confirmed",
            self._runtime_registration.storage_locator,
            devices,
        )

    def flush_execution_reports(self, timeout_s: float = 0.0) -> None:
        """Notify delivery of existing originals and optionally wait within the supplied bound."""
        progress = self._control.close_progress()
        if not isinstance(progress, RuntimeCloseReport) or not progress.complete:
            self._execution_report_delivery.drain(timeout_s)

    def root_admission(self) -> RootAdmission:
        """Check root slot, authority and delivery capacity without starting work."""
        from lagrange_os.runtime.runs.reset import root_admission

        return root_admission(self)

    def revoke_run(
        self,
        spec: RunSpec,
        *,
        reset_id: str,
        reason: str,
        execution_generation: int,
        timeout_s: float = 5.0,
    ) -> RunResetProgress:
        """Revoke one original Start, request normal tree cleanup, and read its fixed lineage."""
        from lagrange_os.runtime.runs.reset import revoke_run

        return revoke_run(
            self,
            spec,
            reset_id=reset_id,
            reason=reason,
            execution_generation=execution_generation,
            timeout_s=timeout_s,
        )

    def start(self, spec: RunSpec, *, execution_generation: int = 1) -> RunHandle:
        """Admit or replay the exact original root request through Control."""
        reject_waiting_reentry(self)
        return start_root_run(self, spec, execution_generation=execution_generation)

    def resume_start(self, run_id: str, *, running_record_id: str | None = None) -> RunHandle:
        """Resume the original intake; an identified running gate must have its exact ACK."""
        reject_waiting_reentry(self)
        return resume_root_start(self, run_id, running_record_id=running_record_id)

    def subscribe_start_completion(
        self, run_id: str, callback: Callable[[], None]
    ) -> Callable[[], None]:
        """Wake a caller holding a pending Run ID once its local intake has left Control.

        A prior handoff wakes immediately. The notification grants no authority and
        carries no outcome. Use resume_start on the same ID to obtain its actual receipt.
        The returned function detaches a still-pending notification.
        """
        return self._control.subscribe_activation(run_id, callback)

    def _resume_start(self, run_id: str) -> None:
        local = self._control.find_snapshot(run_id)
        if local is not None and not local.execution_admitted and not local.terminal_committed:
            self._work.submit("start", run_id)

    def _submit_run(self, run_id: str, *, wait: bool = False) -> RunHandle:
        return self._dispatcher.submit(run_id, wait=wait)

    def _sync_control_input(self, run_id: str) -> None:
        from lagrange_os.runtime.runs.control_input import sync_control_input

        sync_control_input(self, run_id)

    def _can_dispatch(self, run_id: str) -> bool:
        if not self._control.execution_permitted(run_id):
            return False
        if self._control.is_diagnostic_run(run_id):
            return True
        components = self._components.get(run_id)
        bridge = components.runtime_device_bridge if components is not None else None
        return bridge is None or bridge.execution_allowed()

    def _create_child_run(self, request: DelegateRequest) -> str:
        return create_child_run(self, request)

    def list_child_runs(self, parent_run_id: str) -> tuple[RunHandle, ...]:
        """Read direct children from canonical lineage."""
        return list_child_runs(self, parent_run_id)

    def get_parent_run(self, child_run_id: str) -> RunHandle | None:
        """Read the original canonical parent."""
        return get_parent_run(self, child_run_id)

    def close_progress(self) -> RuntimeCloseReport | None:
        """Read existing cleanup facts without I/O, new work or renewed waiting budgets."""
        progress = self._control.close_progress()
        if not isinstance(progress, RuntimeCloseReport):
            return None
        if progress.complete and not self._control.work.is_idle():
            return replace(progress, complete=False, pending_core_resources=("control_worker",))
        return progress

    def _register_close_progress_callback(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register an internal close wakeup without invoking public subscription hooks."""
        token = object()
        with self._close_progress_lock:
            self._close_progress_callbacks[token] = callback

        def unsubscribe() -> None:
            with self._close_progress_lock:
                self._close_progress_callbacks.pop(token, None)

        return unsubscribe

    def subscribe_close_progress(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Subscribe a wakeup, immediately signal after registration, and return unsubscribe.

        Notifications run outside internal locks and carry no execution permission.
        The caller reads ``close_progress`` after each wake; duplicate wakes are valid.
        """
        if not callable(callback):
            raise TypeError("Close progress callback must be callable.")
        unsubscribe = self._register_close_progress_callback(callback)
        self._signal_close_progress(callback)
        return unsubscribe

    def _notify_close_progress(self) -> None:
        if not self._control.is_closing:
            return
        with self._close_progress_lock:
            callbacks = tuple(self._close_progress_callbacks.values())
        for callback in callbacks:
            self._signal_close_progress(callback)

    @staticmethod
    def _signal_close_progress(callback: Callable[[], None]) -> None:
        try:
            callback()
        except Exception as error:
            _LOGGER.error(
                "Close progress listener failed.",
                extra=structured_log_extra(error_type=type(error).__name__),
            )

    def close(self, *, scope: Literal["local", "scene"] = "scene") -> RuntimeCloseReport:
        """Seal execution and advance cleanup in the scope fixed by the first cutoff.

        Local shutdown retains stop, Run and resource duties without reporting scene
        cleanup. Use scene scope only for a scene owner ending the activation.
        """
        if scope not in ("local", "scene"):
            raise ValueError("Unknown Runtime shutdown scope.")
        from lagrange_os.runtime.runs.shutdown import close_runtime

        return close_runtime(self, scope=scope)

    def report_anomaly(self, report: AnomalyReport) -> AnomalyReportResult:
        """Contain immediately; pending retains the original input without a canonical ACK."""
        return report_anomaly(self, report)

    def _on_anomaly_ingested(self, outcome: AnomalyIngestOutcome) -> None:
        self._recovery.ingest(outcome)

    def report_operation_status(self, update: OperationStatusUpdate) -> OperationResultReceipt:
        """Accept pushed and queried results through the same canonical acceptance owner."""
        return report_operation_status(self, update)

    def request_device_effect_verification(
        self,
        root_run_id: str,
        target_run_id: str,
        target_operation_id: str,
        *,
        reason: str,
        timeout_s: float = 120.0,
    ) -> RecoveryHumanVerification:
        """Request one human observation of a stopped original action with unknown effect.

        The active root must contain the original action and stop evidence.
        The request is persisted before provider submission. Repeats return the same
        task and deadline; stale, closing or unsupported targets raise RuntimeContractError.
        No original provider fact or device admission is changed by this call.
        """
        from lagrange_os.runtime.recovery.effect_verification import (
            request_device_effect_verification,
        )

        return request_device_effect_verification(
            self,
            root_run_id,
            target_run_id,
            target_operation_id,
            reason=reason,
            timeout_s=timeout_s,
        )

    def find_device_effect_verification(
        self, root_run_id: str, target_run_id: str, target_operation_id: str
    ) -> RecoveryHumanVerification | None:
        """Recover an existing original association after a lost request response.

        Match the exact target in the root's confirmed snapshot, including expired
        or historical associations. None means no match in that snapshot, not
        rejection of an in-flight request. Unknown roots raise KeyError and read
        failures propagate. Multiple matches raise RuntimeContractError with code
        recovery.effect_verification.ambiguous. No task, proof, reconciliation or
        execution authority is created. Read acceptance by the returned request_id
        with read_device_effect_verification.
        """
        from lagrange_os.runtime.recovery.effect_verification import (
            find_device_effect_verification,
        )

        return find_device_effect_verification(
            self, root_run_id, target_run_id, target_operation_id
        )

    def read_device_effect_verification(
        self, root_run_id: str, request_id: str
    ) -> DeviceEffectVerificationStatus:
        """Read original human evidence and its separate OS acceptance without a write.

        An accepted proof supports a new proposal; ordinary device admission remains
        mandatory. Unknown request IDs raise KeyError. Provider FAILED/UNKNOWN remains
        unchanged for every answer, including completed.
        """
        from lagrange_os.runtime.recovery.effect_verification import read_device_effect_verification

        return read_device_effect_verification(self, root_run_id, request_id)

    def device_effect_inference_context(
        self, root_run_id: str, target_run_id: str, target_operation_id: str
    ) -> DeviceEffectInferenceContext:
        """Read historical Stop and dispatch evidence without submitting or granting work.

        Invalid scope or unavailable original evidence raises RuntimeContractError.
        Contained and recovered active roots are supported; submit revalidates.
        """
        from lagrange_os.runtime.recovery.app_effect_inference import (
            device_effect_inference_context,
        )

        return device_effect_inference_context(
            self, root_run_id, target_run_id, target_operation_id
        )

    def submit_device_effect_inference(
        self,
        root_run_id: str,
        target_run_id: str,
        target_operation_id: str,
        *,
        target_action_id: str,
        query_run_id: str,
        query_digest: str,
        inference_digest: str,
        outcome: Literal["completed", "not_completed"],
        expected_generation: int,
        expected_fence_revision: int,
    ) -> AppDeviceEffectInference:
        """Accept an App inference over a real successful restricted query child.

        query_digest is stable_json_hash(to_json_dict(self.result(query_run_id))).
        Exact duplicates retain their proof; conflicts reject. Unknown writes must
        be read back, never blindly resubmitted. No provider or human fact changes.
        """
        from lagrange_os.runtime.recovery.app_effect_inference import submit_device_effect_inference

        return submit_device_effect_inference(
            self,
            root_run_id,
            target_run_id,
            target_operation_id,
            target_action_id=target_action_id,
            query_run_id=query_run_id,
            query_digest=query_digest,
            inference_digest=inference_digest,
            outcome=outcome,
            expected_generation=expected_generation,
            expected_fence_revision=expected_fence_revision,
        )

    def read_device_effect_inference(
        self, root_run_id: str, target_run_id: str, target_operation_id: str
    ) -> AppDeviceEffectInference | None:
        """Read only the original App proof; None is not rejection evidence for a write."""
        from lagrange_os.runtime.recovery.app_effect_inference import read_device_effect_inference

        return read_device_effect_inference(self, root_run_id, target_run_id, target_operation_id)

    def _report_operation_status(self, update: OperationStatusUpdate) -> OperationResultReceipt:
        return report_operation_status(self, update)

    def resume_if_unblocked(self, run_id: str) -> RunHandle:
        """Request progression under live authority, or read an already settled Run handle."""
        reject_waiting_reentry(self)
        return resume_if_unblocked(self, run_id)

    def cancel(self, run_id: str, reason: str | None = None) -> RunCancelReceipt:
        """Accept safety control without waiting for business terminal storage or Stop
        completion.
        """
        return cancel_run(self, run_id, reason)

    def force_release_root_slot(
        self,
        *,
        reason: str,
        expected_root_run_id: str | None = None,
        expected_execution_generation: int | None = None,
    ) -> RootSlotForceReleaseReceipt:
        """Operator escape hatch: detach a stuck root tree and release root_slot.

        If supplied, expected_root_run_id must match the current root under
        the admission lock. A stale or repeated request is a no-op.
        Pending registrations lose execution authority immediately. Their
        original writers remain responsible for settling prior writes.
        Requires an audit reason. During close the caller must name the original
        root. Releasing it never reopens admission or proves a device stop. Detaches established
        trees and their device leases when no registration remains in flight,
        records degraded cleanup and structured audit telemetry, wakes any
        RootSlotOccupied release subscribers, and unblocks subsequent start()
        calls. Raises ValueError for a blank reason and runtime.closed for an
        unscoped release during shutdown.
        """
        from lagrange_os.runtime.recovery.operator_recovery import force_release_root_slot

        return force_release_root_slot(
            self,
            reason=reason,
            expected_root_run_id=expected_root_run_id,
            expected_execution_generation=expected_execution_generation,
        )

    def release_device_isolation(
        self, device_id: str, *, isolation_id: str, request_id: str | None = None
    ) -> bool:
        """Release one matching software isolation without changing physical evidence."""
        from lagrange_os.runtime.recovery.isolation import release_device_isolation

        return release_device_isolation(
            self, device_id, isolation_id=isolation_id, request_id=request_id
        )

    def force_clear_device_fences(
        self, device_id: str, *, reason: str
    ) -> DeviceFenceForceClearReceipt:
        """Operator escape hatch: clear stuck device fences without restarting Runtime.

        Requires a non-empty device_id, non-empty audit reason and an open
        Runtime. Clears disconnect, operation, explicit and anomaly fences (plus
        any stale scope fence on an unbound device), refreshes physical status
        publication and records degraded cleanup and audit telemetry. Raises
        ValueError for blank inputs and RuntimeContractError with code
        runtime.device.not_found or runtime.closed on unknown devices or close.
        """
        from lagrange_os.runtime.recovery.operator_recovery import force_clear_device_fences

        return force_clear_device_fences(self, device_id, reason=reason)

    def progress(self, run_id: str) -> RunProgress:
        """Distinguish confirmed business facts, a pending ending decision and actual cleanup."""
        status = self.status(run_id)
        local = self._control.find_snapshot(run_id)
        if local is None:
            # The provider verifies terminal and complete cleanup history;
            # absence of a local owner never grants a new execution permission.
            if status not in {"succeeded", "failed", "cancelled"}:
                status = self.status(run_id)
            return RunProgress(run_id, status, True, False, True)
        pending = status not in {"succeeded", "failed", "cancelled"} and (
            local.terminal is not None and not local.terminal_committed or local.ending_requested
        )
        return RunProgress(
            run_id,
            status,
            local.blocked,
            pending,
            local.cleanup_settled,
        )

    def recovery_context(self, run_id: str) -> RecoveryContext | None:
        """Read canonical causes, stop evidence and current restrictions.

        Concurrent fact changes raise RunRevisionConflict instead of mixing
        versions; the caller owns any bounded re-read of this projection.
        """
        return self._state_port.read_recovery(run_id)

    def business_recovery_context(
        self,
        root_run_id: str,
        *,
        expected_generation: int | None = None,
        expected_revision: int | None = None,
    ) -> BusinessRecoveryContext:
        """Inspect the original blocked root's restricted business input without dispatch.

        Stale revisions/generations and non-root scopes are rejected. The optional
        root AgentLoop.recover hook receives the same typed input automatically.
        This read neither releases containment nor proves a physical stop.
        """
        from lagrange_os.runtime.recovery.business import recovery_context

        return recovery_context(
            self,
            root_run_id,
            expected_generation=expected_generation,
            expected_revision=expected_revision,
        )

    def run_device_views(self, run_id: str) -> tuple[RunDeviceView, ...]:
        """Read this Run's local device eligibility projection."""
        components = self._components.get(run_id)
        if components is None:
            self._require_run(run_id)
            components = self._components.get(run_id)
        bridge = components.runtime_device_bridge if components is not None else None
        return () if bridge is None else bridge.run_device_views()

    def device_query_context(
        self, root_run_id: str, source_run_id: str, source_operation_id: str
    ) -> DeviceQueryContext:
        """Read current ordinary query input for one canonical independently stopped source.

        Requires a runnable root and its exact retained physical binding. Unavailable,
        stale or foreign sources raise RuntimeContractError. This read grants no
        execution, motion or Stop authority; the admitted Tool rechecks all facts.
        """
        from lagrange_os.runtime.devices.query_admission import read_device_query_context

        return read_device_query_context(self, root_run_id, source_run_id, source_operation_id)

    def operation_context(self, run_id: str, operation_id: str) -> OperationContext | None:
        """Read original execution ownership and current canonical result evidence."""
        record = self._state_port.read_operation(run_id, operation_id)
        return self._operation_context(record) if record is not None else None

    def _operation_context(
        self,
        record: OperationRecord,
        *,
        groups: Mapping[str, object] | None = None,
        root_run_id: str | None = None,
    ) -> OperationContext:
        ref = record.ref
        if ref.decision_group_id is None:
            group = None
        elif groups is not None and ref.decision_group_id in groups:
            group = groups[ref.decision_group_id]
        else:
            group = self._state_port.read_group(ref.run_id, ref.decision_group_id)
        return OperationContext(
            record=record,
            root_run_id=root_run_id or self._root_id_for_run(ref.run_id),
            action_id=decision_action_id(ref.decision_group_id, ref.decision_index)
            if ref.decision_group_id is not None and ref.decision_index is not None
            else None,
            control_generation=getattr(group, "control_generation", None)
            if group is not None
            else None,
        )

    def list_operation_contexts(self, run_id: str) -> tuple[OperationContext, ...]:
        """Read retained execution records through the canonical indexed query."""
        records = self._state_port.read_operations(run_id)
        if not records:
            return ()
        root_run_id = self._root_id_for_run(run_id)
        group_ids = tuple(
            dict.fromkeys(
                record.ref.decision_group_id
                for record in records
                if record.ref.decision_group_id is not None
            )
        )
        groups = self._state_port.read_groups_batch(run_id, group_ids) if group_ids else {}
        return tuple(
            self._operation_context(record, groups=groups, root_run_id=root_run_id)
            for record in records
        )

    def result(self, run_id: str) -> RunResult:
        """Return the latest confirmed business result; unknown commits never publish success."""
        try:
            result = self._state_port.load_result(run_id)
        except KeyError as error:
            if error.args != (run_id,):
                raise
            raise RuntimeContractError(
                "runtime.run.not_found", f"Run not found: {run_id}"
            ) from error
        assert result is not None
        return result

    def status(self, run_id: str) -> RunStatus:
        """Read only the latest committed business status."""
        try:
            return self._state_port.read_control(run_id).status
        except KeyError as error:
            if error.args != (run_id,):
                raise
            raise RuntimeContractError(
                "runtime.run.not_found", f"Run not found: {run_id}"
            ) from error

    def extension_snapshot(self, run_id: str) -> ExtensionSnapshot:
        """Read the exact once-adopted activation snapshot from canonical storage."""
        handle = self._require_run(run_id)
        value = self._state_port._read(
            run_id, storage.ReadOriginal(storage.OriginalRef("activation", 1, run_id))
        ).value
        if not isinstance(value, storage.OriginalRecord) or not isinstance(
            value.payload, ExtensionSnapshot
        ):
            raise RuntimeContractError(
                "runtime.extension.snapshot_missing", "Canonical activation snapshot is missing."
            )
        if value.payload.snapshot_id != handle.extension_snapshot_id:
            raise RuntimeContractError(
                "runtime.extension.snapshot_conflict",
                "Activation identity differs from the original Run.",
            )
        return value.payload

    def checkpoint(self, run_id: str, *, expected_revision: int | None = None) -> Checkpoint:
        """Export one committed version without invoking providers or changing facts.

        An explicit stale revision raises ``RunRevisionConflict``. With no
        revision supplied, capture the current version and still reject a
        concurrent fact change rather than silently exporting another version.
        """
        if expected_revision is not None and (
            type(expected_revision) is not int or expected_revision < 0
        ):
            raise ValueError("Checkpoint expected_revision must be nonnegative.")
        snapshot = self._state_port.capture(
            run_id, expected_revision=expected_revision
        ).materialize()
        return Checkpoint(snapshot.state_revision, snapshot.state, snapshot.result)

    def components(self, run_id: str) -> HarnessComponents:
        """Inspect retained live component instances for diagnostics."""
        if self._control.find_snapshot(run_id) is None:
            raise RuntimeContractError(
                "runtime.run.not_live", "Run components have completed their local lifecycle."
            )
        return self._components[run_id]

    def _append_event(self, run_id: str, event_type: str, payload: dict[str, object]) -> None:
        self._diagnostics.emit(run_id, event_type, payload)

    def _commit_terminal_run(self, *, state: RunState, result: RunResult) -> RunHandle:
        return commit_terminal_run(self, state=state, result=result)

    def _root_id_for_run(self, run_id: str) -> str:
        local = self._control.find_snapshot(run_id)
        if local is not None:
            return local.root_run_id
        current = run_id
        while (parent := self._state_port.require_parent_run_id(current)) is not None:
            current = parent
        return current

    def _require_run(self, run_id: str) -> RunHandle:
        try:
            return read_run_handle(self, run_id)
        except KeyError as error:
            raise RuntimeContractError(
                "runtime.run.not_found", f"Run not found: {run_id}"
            ) from error

    def _new_run_id(self) -> str:
        return f"run_{uuid4().hex}"
