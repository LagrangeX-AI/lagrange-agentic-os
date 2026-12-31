"""Own physical connections, telemetry and cross-root safety for one Runtime.

Initialization failures are isolated per device. Late resources remain owned
until cleanup settles them; an initialization timeout never releases ownership.
The private lock protects physical connection evidence only. RuntimeControl
owns Run permissions and resource usage; no provider runs under this lock.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from threading import Event, RLock, Thread
from typing import Literal

from lagrange_os.common.errors import StructuredError
from lagrange_os.device_api.contracts import (
    DeviceCleanupResult,
    DeviceInitializationDeps,
)
from lagrange_os.device_api.contracts.initialization import (
    DeviceIsolationRelease,
    IsolationSendFailed,
    ReconnectCheck,
    ReconnectDisposition,
)
from lagrange_os.device_api.execution import DeviceExecutor, DeviceProfile
from lagrange_os.runtime.contracts.close_report import DeviceCleanupReport, DeviceStopResult
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.contracts.scene import RuntimeScene
from lagrange_os.runtime.control import ConstructionTicket, PhysicalRevision, RuntimeControl
from lagrange_os.runtime.control.incoming import IsolationRelease
from lagrange_os.runtime.devices import device_cleanup, device_initialization
from lagrange_os.runtime.devices.device_stage import (
    DeviceStageBudget,
)
from lagrange_os.runtime.world_state.device_status import (
    AvailabilityReason,
    DeviceRuntimeStatus,
    DeviceRuntimeStatusReporter,
    InitializationState,
)
from lagrange_os.runtime.world_state.observation import RuntimeObservationSink
from lagrange_os.runtime.world_state.observation_delivery import RuntimeObservationDelivery
from lagrange_os.world_state.observation import ObservationBinding

from .device_transports import RuntimeDeviceTransports

_InitPhase = Literal["queued", "constructing", "initializing", "ready", "failed", "cancelled"]


@dataclass(frozen=True)
class DeviceOwnerSnapshot:
    """Immutable local ownership identity used to route delayed device callbacks."""

    device_id: str
    root_run_id: str
    generation: int


@dataclass(frozen=True)
class DeviceFactsSnapshot:
    """Immutable pool-owned facts that survive every Run of this Runtime.

    Run-scoped narrowing (branch control, fences, recovery blocking, profile and
    child grants) is applied by the caller on top of these facts; it is not
    mixed in here because a Run scope does not exist between Runs.
    """

    device_id: str
    initialization_state: InitializationState
    connected: bool
    owner_run_id: str | None
    unsafe: bool
    pending_initialization: bool
    closed: bool
    error: StructuredError | None
    fenced: bool = False
    busy: bool = False
    releasing: bool = False
    isolation_id: str | None = None
    isolation_release: IsolationRelease | None = None

    @property
    def available(self) -> bool:
        """Return whether new work may be selected for this device right now."""

        return (
            self.initialization_state == "ready"
            and self.connected
            and not self.unsafe
            and not self.pending_initialization
            and not self.closed
        )

    @property
    def availability_reason(self) -> AvailabilityReason:
        """Distinguish normal busy/releasing occupancy from safety isolation or failures."""

        if self.available:
            return "ready"
        if self.closed:
            return "closing"
        if self.initialization_state == "failed":
            return "failed"
        if self.initialization_state != "ready" or self.pending_initialization:
            return "initializing"
        if not self.connected:
            return "disconnected"
        if self.fenced:
            return "fenced"
        if self.busy:
            return "busy"
        if self.releasing:
            return "releasing"
        return "not_ready"


@dataclass
class _DeviceResource:
    """Physical connection and returned cleanup evidence; no Run permissions."""

    profile: DeviceProfile
    sink: RuntimeObservationSink
    physical: object | None = None
    connected: bool = False
    physical_revision: PhysicalRevision = field(default_factory=PhysicalRevision)
    executor: DeviceExecutor | None = None
    construction: ConstructionTicket | None = None
    resource_id: str | None = None
    phase: _InitPhase = "queued"
    error: StructuredError | None = None
    thread: Thread | None = None
    initialization_call_exited: Event = field(default_factory=Event)
    # Two different facts. ``provider_entered`` means this Runtime called
    # into the provider, so side effects may exist even without a handle.
    # ``physical`` is the releasable handle itself.
    provider_entered: bool = False
    stop_result: DeviceStopResult | None = None
    cleanup_evidence: DeviceCleanupResult | None = None
    reporting_stopped: bool = False
    callbacks_drained: bool = False
    connection_closed: bool = False
    cleanup_error: StructuredError | None = None
    cleanup_thread: Thread | None = None
    cleanup_requested: bool = False
    cleanup_reserved: bool = False
    cleanup_call_exited: Event = field(default_factory=Event)
    cleanup_progress: int = 1
    cleanup_observed: int = 0


class RuntimeDeviceResources:
    """Own physical objects until Runtime close, retaining unsafe task identities."""

    def __init__(
        self,
        profiles: Iterable[DeviceProfile],
        *,
        observation_delivery: RuntimeObservationDelivery,
        scene: RuntimeScene,
        observation_bindings: tuple[ObservationBinding, ...],
        status_reporter: DeviceRuntimeStatusReporter,
        control: RuntimeControl,
        budget: DeviceStageBudget,
        runtime_instance_id: str,
        on_settled: Callable[[tuple[str, ...]], None] | None = None,
        prepare_reconnect: Callable[[str, int], ReconnectCheck | ReconnectDisposition]
        | None = None,
    ) -> None:
        self.control = control
        self.transports = RuntimeDeviceTransports(
            control,
            runtime_instance_id=runtime_instance_id,
            on_settled=(lambda: on_settled(())) if on_settled is not None else None,
        )
        self._runtime_instance_id = runtime_instance_id
        self._status = status_reporter
        self._prepare_reconnect = prepare_reconnect
        self._on_settled = on_settled
        self._device_timeout_s = budget.per_device_s
        self._stage_timeout_s = budget.stage_s
        self._lock = RLock()
        self._closed = False
        self._started = False
        self._stage_done = Event()
        self._status_version = 0
        self._orchestrator: Thread | None = None
        self._resources: dict[str, _DeviceResource] = {}
        for profile in profiles:
            for instance in profile.topology.instances:
                if instance.device_id in self._resources:
                    raise RuntimeContractError(
                        "runtime.device.identity_conflict",
                        f"Device id is registered by multiple integrations: {instance.device_id}",
                    )
                resource = _DeviceResource(
                    profile,
                    RuntimeObservationSink(
                        observation_delivery,
                        scene,
                        runtime_instance_id,
                        tuple(
                            item
                            for item in observation_bindings
                            if item.device_id == instance.device_id
                        ),
                    ),
                )
                control.devices.register_device(
                    instance.device_id, physical_clock=resource.physical_revision
                )
                self._resources[instance.device_id] = resource

    @property
    def device_ids(self) -> tuple[str, ...]:
        """Return the complete fixed catalogue in construction order."""

        with self._lock:
            return tuple(self._resources)

    def initialize(self) -> None:
        """Run the bounded device stage; see ``device_initialization``."""

        device_initialization.run_stage(self)

    # -- facts -----------------------------------------------------------------

    def facts(self, device_id: str) -> DeviceFactsSnapshot | None:
        """Copy physical facts before reading the independent Control domain."""
        with self._lock:
            resource = self._resources.get(device_id)
            if resource is None:
                return None
            facts = self._facts_locked(device_id, resource)
        return self._with_control(facts)

    def all_facts(self) -> tuple[DeviceFactsSnapshot, ...]:
        """Read physical facts once, then overlay permission without nesting locks."""
        with self._lock:
            facts = tuple(self._facts_locked(key, value) for key, value in self._resources.items())
        return tuple(self._with_control(item) for item in facts)

    def _facts_locked(self, device_id: str, resource: _DeviceResource) -> DeviceFactsSnapshot:
        return DeviceFactsSnapshot(
            device_id=device_id,
            initialization_state=_initialization_state(resource.phase),
            connected=resource.connected and not resource.cleanup_requested,
            owner_run_id=None,
            unsafe=False,
            pending_initialization=self._pending_initialization_locked(resource),
            closed=resource.cleanup_requested,
            error=resource.error,
        )

    @staticmethod
    def _pending_initialization_locked(resource: _DeviceResource) -> bool:
        return resource.phase in {"queued", "constructing", "initializing"} or (
            resource.thread is not None and resource.thread.is_alive()
        )

    def _with_control(self, facts: DeviceFactsSnapshot) -> DeviceFactsSnapshot:
        lease = self.control.devices.device_snapshot(facts.device_id)
        fence_reasons = () if lease is None else lease.fence_reasons
        # An in-flight call can still own the device after software isolation ends.
        isolated = lease is not None and lease.isolation_id is not None
        releasing = "scope" in fence_reasons or (
            not isolated and ("operation" in fence_reasons or "anomaly" in fence_reasons)
        )
        busy = any(
            call.request.device_id == facts.device_id
            and (
                not call.reporting_only
                or lease is None
                or call.request.dispatch_epoch == lease.dispatch_epoch
            )
            for call in self.control.calls.invocations()
        )
        unsafe = lease is None or lease.fenced or not lease.ready or busy
        return replace(
            facts,
            owner_run_id=None if lease is None else lease.run_id,
            unsafe=unsafe,
            fenced=isolated,
            busy=busy,
            releasing=releasing,
            isolation_id=lease.isolation_id if lease else None,
            isolation_release=lease.isolation_release if isolated and lease else None,
        )

    def publish_status(self, device_id: str) -> None:
        """Stamp physical evidence before taking any Control snapshot.

        A delayed publisher retains its earlier sequence, so it cannot attach
        an old Control snapshot to a later status version. This projection never
        grants permission; actual dispatch still claims Control atomically.
        """
        with self._lock:
            resource = self._resources.get(device_id)
            if resource is None:
                return
            facts = self._facts_locked(device_id, resource)
            self._status_version += 1
            version = self._status_version
        facts = self._with_control(facts)
        self._status.publish(
            device_id,
            DeviceRuntimeStatus(
                initialization_state=facts.initialization_state,
                connected=facts.connected,
                available=facts.available,
                error=facts.error,
                availability_reason=facts.availability_reason,
                isolation_id=facts.isolation_id,
                isolation_release=facts.isolation_release,
            ),
            version=version,
        )

    def publish_all_statuses(self) -> None:
        """Re-sample and publish live local status for every registered device."""
        for device_id in self.device_ids:
            self.publish_status(device_id)

    # -- connection callbacks ---------------------------------------------------

    def _connection_deps(
        self, device_id: str, resource: _DeviceResource
    ) -> DeviceInitializationDeps:
        generation = resource.sink.generation
        return DeviceInitializationDeps(
            observations=resource.sink,
            runtime_instance_id=self._runtime_instance_id,
            register_transport=lambda key, handle: self.transports.register(
                key, handle, construction=resource.construction, device_id=device_id
            ),
            set_connected=lambda connected: self._set_connected(
                device_id, connected, generation=generation
            ),
            renew_connection=lambda: self._renew_connection(device_id, generation=generation),
            begin_reconnect_check=lambda: self._begin_reconnect_check(device_id, generation),
        )

    def request_isolation_release(
        self, device_id: str, anomaly_id: str, isolation_id: str, request_id: str
    ) -> Future[bool] | None:
        """Forward the identified decision through the device's current physical adapter."""
        with self._lock:
            resource = self._resources[device_id]
            if self._closed or resource.cleanup_requested or resource.phase != "ready":
                raise IsolationSendFailed()
            physical = resource.physical
        if not isinstance(physical, DeviceIsolationRelease):
            raise IsolationSendFailed()
        return physical.request_isolation_release(anomaly_id, isolation_id, request_id)

    def _begin_reconnect_check(
        self, device_id: str, generation: int
    ) -> ReconnectCheck | ReconnectDisposition:
        with self._lock:
            resource = self._resources[device_id]
            if (
                self._prepare_reconnect is None
                or resource.sink.generation != generation
                or resource.cleanup_requested
                or not resource.connected
                or resource.phase in ("cancelled", "failed")
            ):
                return ReconnectDisposition.FINISHED
            if resource.phase != "ready":
                return ReconnectDisposition.WAIT
            revision = resource.physical_revision.value
        return self._prepare_reconnect(device_id, revision)

    def _set_connected(self, device_id: str, connected: bool, *, generation: int) -> None:
        if not isinstance(connected, bool):
            raise TypeError("Connection state must be bool.")
        with self._lock:
            resource = self._resources[device_id]
            # Reject revoked generations; shutdown notifications still update local facts.
            if resource.sink.generation != generation or resource.connected == connected:
                return
            ready = resource.phase == "ready"
            revision = resource.physical_revision.advance(disconnected=ready and not connected)
            resource.connected = connected
            if connected and resource.error:
                if resource.error.code == "device.connection.unavailable":
                    resource.error = None
        if ready:
            self.control.devices.set_device_ready(device_id, connected, physical_revision=revision)
        self.publish_status(device_id)

    def _renew_connection(self, device_id: str, *, generation: int) -> DeviceInitializationDeps:
        with self._lock:
            resource = self._resources[device_id]
            if resource.cleanup_requested or resource.sink.generation != generation:
                raise RuntimeContractError(
                    "runtime.device.connection_revoked", "Cannot renew a revoked connection."
                )
            revision = resource.physical_revision.advance(disconnected=True)
            previous = resource.sink
            resource.sink = replace(previous, generation=generation + 1)
            resource.connected = False
            deps = self._connection_deps(device_id, resource)
        self.control.devices.set_device_ready(device_id, False, physical_revision=revision)
        previous.close()
        self.publish_status(device_id)
        return deps

    def is_connected(self, device_id: str) -> bool:
        """Return connection availability, independently of telemetry ACKs."""
        with self._lock:
            resource = self._resources.get(device_id)
            return (
                resource is not None
                and not resource.cleanup_requested
                and resource.connected
                and resource.phase == "ready"
            )

    def owner_run_id(self, device_id: str) -> str | None:
        """Read the single local permission owner."""
        lease = self.control.devices.device_snapshot(device_id)
        return None if lease is None else lease.run_id

    def owner_snapshot(self, device_id: str) -> DeviceOwnerSnapshot | None:
        """Capture original ownership for a delayed connection callback."""
        lease = self.control.devices.device_snapshot(device_id)
        if lease is None or lease.run_id is None or lease.generation is None:
            return None
        root = self.control.snapshot(lease.run_id).root_run_id
        return DeviceOwnerSnapshot(device_id, root, lease.generation)

    def executor(self, device_id: str) -> DeviceExecutor | None:
        """Read an actual initialized handle without granting execution permission."""
        with self._lock:
            resource = self._resources.get(device_id)
            return None if resource is None else resource.executor

    def acquire(self, device_id: str, *, root_run_id: str) -> DeviceExecutor:
        """Bind an initialized resource through the sole Control device owner."""
        executor = self.executor(device_id)
        lease = self.control.devices.claim_device(device_id, root_run_id)
        if executor is None or lease is None:
            raise RuntimeContractError(
                "device.scope.owner_conflict", "Device is unavailable or owned by another scope."
            )
        self.publish_status(device_id)
        return executor

    # -- shutdown ---------------------------------------------------------------

    def stop_admission(self) -> None:
        """Seal Runtime construction; admitted factories retain their actual users."""
        self.control.cutoff(kind="close", reason="device resource shutdown")

    def close(self, *, device_ids: frozenset[str] | None = None) -> None:
        """Seal only admitted bindings and their sinks; each worker claims its original users."""
        self.stop_admission()
        with self._lock:
            if device_ids is None:
                self._closed = True
            candidates = tuple(
                (device_id, resource)
                for device_id, resource in self._resources.items()
                if not resource.cleanup_requested
                and (device_ids is None or device_id in device_ids)
            )
        for device_id, resource in candidates:
            if device_ids is not None and (
                resource.resource_id is None
                or not self.control.resources.seal_idle_for_cleanup(resource.resource_id)
            ):
                continue
            with self._lock:
                if resource.cleanup_requested:
                    continue
                revision = resource.physical_revision.advance(disconnected=True)
                resource.cleanup_requested = True
                sink = resource.sink
            self.control.devices.set_device_ready(device_id, False, physical_revision=revision)
            sink.close()
        self.advance_cleanup()

    def advance_cleanup(self) -> None:
        """Start cleanup for devices that became eligible since the last pass."""

        device_cleanup.advance(self)

    def retained_device_ids(self) -> tuple[str, ...]:
        """Return devices withheld from cleanup because their Run has not settled."""

        return device_cleanup.retained_device_ids(self)

    def cleanup_reports(self) -> tuple[DeviceCleanupReport, ...]:
        """Report the complete catalogue, including failed and pending members."""

        return device_cleanup.reports(self)

    def join_cleanup(self, deadline: float) -> None:
        """Wait for the running cleanup tasks up to one shared deadline."""

        device_cleanup.join(self, deadline)
        if all(report.settled for report in self.cleanup_reports()):
            self.transports.close(deadline)

    def active_cleanup_device_ids(self) -> tuple[str, ...]:
        """Return devices whose cleanup task has not exited yet."""

        return device_cleanup.active_device_ids(self)

    def _on_initialization_settled(self, device_id: str) -> None:
        """Continue this device's cleanup once its initialization has ended."""

        device_cleanup.on_initialization_settled(self)
        self.notify_settled()

    def notify_settled(self, reporter_run_ids: tuple[str, ...] = ()) -> None:
        """Hand actual resource progress to its Runtime owner outside every device lock."""
        if self._on_settled is not None:
            self._on_settled(reporter_run_ids)

    def notify_cleanup_progress(self, device_id: str) -> None:
        """A real provider event requests one evidence pass without granting completion."""
        with self._lock:
            self._resources[device_id].cleanup_progress += 1
        self.notify_settled()

    def request_cleanup_progress(self) -> None:
        """An explicit caller may request one more pass against the same original budget."""
        self.transports.request_progress()
        with self._lock:
            for resource in self._resources.values():
                resource.cleanup_progress += 1

    def physical_initialization_started(self) -> bool:
        """Return whether any device construction was ever entered."""

        with self._lock:
            return any(resource.provider_entered for resource in self._resources.values())

    def pending_initialization_device_ids(self) -> tuple[str, ...]:
        """Return devices whose construction or initialization has not exited."""

        return tuple(fact.device_id for fact in self.all_facts() if fact.pending_initialization)

    def owns_thread(self, thread_id: int) -> bool:
        """Identify live initialization/cleanup workers to reject self-waits."""

        with self._lock:
            orchestrator = self._orchestrator
            threads = [
                thread
                for resource in self._resources.values()
                for thread in (resource.thread, resource.cleanup_thread)
            ]
        # Thread identifiers can be reused after exit; retained cleanup evidence
        # must not make an unrelated caller look like a Runtime worker.
        return any(
            thread is not None and thread.ident == thread_id and thread.is_alive()
            for thread in (orchestrator, *threads)
        )


def deps_generation(deps: DeviceInitializationDeps) -> int:
    """Read the local connection generation bound to one initialization deps."""

    sink = deps.observations
    generation = getattr(sink, "generation", 0)
    return generation if isinstance(generation, int) else 0


def _initialization_state(phase: _InitPhase) -> InitializationState:
    if phase == "ready":
        return "ready"
    if phase in {"failed", "cancelled"}:
        return "failed"
    return "pending"
