"""Runtime authority and tracked callback work for an original device Operation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from threading import Lock
from types import MappingProxyType
from typing import Literal, Mapping
from uuid import uuid4

from runtime_trace import (
    OS_ROOT_RUN_ID,
    OS_RUN_ID,
    RUNTIME_SCENE_EPOCH,
    RUNTIME_SCENE_ID,
    capture,
    inject,
)

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.operation_evidence import DeviceCloseEvidence, DeviceStopEvidence
from lagrange_os.device_api.contracts.capabilities import (
    CapabilityExecutionContext,
    CapabilityRequest,
    CapabilityResult,
)
from lagrange_os.device_api.contracts.operation_context import (
    DeviceOperationContext,
    DeviceOperationReceipt,
)
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
)
from lagrange_os.harness.operations.results import OperationResultReceipt
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.devices._device_bridge_helpers import (
    _operation_status_update_from_device_result,
)
from lagrange_os.runtime.devices._device_scope import _RunDeviceScope
from lagrange_os.runtime.world_state.observation import RuntimeObservationSink
from lagrange_os.world_state import (
    Observation,
    ObservationAuthority,
    ObservationReceipt,
    ObservationSink,
    ScopedWorldStateReader,
    WorldState,
)

OperationIOScope = Callable[
    [OperationRef, Literal["read", "observation"]], AbstractContextManager[bool]
]


class RuntimeDeviceOperationContext:
    """Retain immutable authority while each external read/write remains tracked.

    Revocation seals ordinary work without disabling final evidence reporting.
    The callback scope delegates admission and actual users to RuntimeControl;
    this handle retains no parallel revocation flag or activity counter.
    """

    def __init__(
        self,
        operation: OperationRef,
        request: CapabilityRequest,
        world_state: ScopedWorldStateReader,
        observations: RuntimeObservationSink,
        *,
        io_scope: OperationIOScope,
        accept_update: Callable[[OperationStatusUpdate], OperationResultReceipt],
        accept_stop: Callable[
            [OperationRef, DeviceStopEvidence | DeviceCloseEvidence], OperationResultReceipt
        ]
        | None = None,
        diagnostics: RuntimeDiagnostics | None = None,
    ) -> None:
        execution = request.execution
        if (
            execution is None
            or operation.device_id is None
            or (
                operation.run_id != execution.run_id
                or operation.operation_id != execution.operation_id
                or operation.dispatch_epoch != execution.dispatch_epoch
                or operation.kind != "device"
            )
        ):
            raise RuntimeContractError(
                "device.context.identity_invalid",
                "Context requires the original bound dispatch identity.",
            )
        if observations.run_id != operation.run_id or observations.action_id != execution.action_id:
            raise RuntimeContractError(
                "device.context.observation_scope_invalid",
                "Observation authority does not match the dispatch.",
            )
        self._context_id = uuid4().hex
        self._operation = operation
        self._execution = execution
        self._world_state = world_state
        # Copy public Runtime-owned configuration, never retain its invocation lifetime.
        self._observation_template = replace(observations)
        carrier: dict[str, str] = {}
        try:
            trusted: dict[str, str | int] = {
                OS_RUN_ID: execution.run_id,
                OS_ROOT_RUN_ID: execution.root_run_id,
                RUNTIME_SCENE_ID: observations.scene.scene_id,
                RUNTIME_SCENE_EPOCH: observations.scene.scene_epoch,
            }
            if diagnostics is not None:
                trusted.update(diagnostics.external_run_attributes(execution.run_id))
            inject(carrier, ctx=capture(trusted=trusted))
        except Exception:  # noqa: BLE001 - diagnostics cannot change dispatch admission.
            carrier.clear()
        self._trace_context = MappingProxyType(carrier)
        self._io_scope = io_scope
        self._accept_update = accept_update
        self._accept_stop = accept_stop
        self._stop_commands: dict[str, tuple[str, str, str]] = {}
        self._stop_lock = Lock()
        self._confirmed_record: OperationRecord | None = None

    def confirmed_record(self) -> OperationRecord | None:
        """Return the latest OperationRecord already accepted through context.report()."""
        with self._stop_lock:
            return self._confirmed_record

    @property
    def context_id(self) -> str:
        """Return the opaque reference for this original dispatch."""
        return self._context_id

    @property
    def execution(self) -> CapabilityExecutionContext:
        """Return immutable original Run, Action and Operation identity."""
        return self._execution

    @property
    def read_only_query(self) -> bool:
        """Keep ordinary device dispatch subject to its original Stop duties."""
        return False

    @property
    def device_id(self) -> str:
        """Return the actual device authorized by the bound Operation."""
        assert self._operation.device_id is not None
        return self._operation.device_id

    @property
    def trace_context(self) -> Mapping[str, str]:
        """Return the original immutable standard carrier, never business authority."""
        return self._trace_context

    def get_world_state(self) -> WorldState:
        """Read the original Run's restricted view, including its child projection."""
        with self._work("read"):
            return self._world_state.get_world_state()

    def observations(self) -> ObservationSink:
        """Return a handle that admits and closes a fresh Runtime sink per write."""
        return _ContextObservations(self)

    def record_observation(self, observation: Observation) -> ObservationReceipt:
        """Track admission; the shared Runtime delivery owner retains accepted items."""
        with self._work("observation"):
            sink = replace(self._observation_template)
            try:
                return sink.report(observation)
            finally:
                sink.close()

    def observation_authorities(self) -> tuple[ObservationAuthority, ...]:
        """Snapshot the original grants while this Operation may still authorize sampling."""
        with self._work("observation"):
            sink = replace(self._observation_template)
            try:
                return sink.authorities()
            finally:
                sink.close()

    def bind_stop_request(
        self,
        kind: Literal["cancel", "close"],
        request_id: str,
        binding_id: str,
        source_generation: str,
    ) -> None:
        """Freeze the at-most-two adapter commands on their original in-process dispatch."""
        command = (request_id, binding_id, source_generation)
        if kind not in {"cancel", "close"} or not all(
            isinstance(v, str) and v.strip() for v in command
        ):
            raise ValueError("Stop command requires its submitted identity and source generation.")
        with self._stop_lock:
            if any(bound[1:] != command[1:] for bound in self._stop_commands.values()):
                raise ValueError("Stop command changed the dispatch binding or source generation.")
            if self._stop_commands.setdefault(kind, command) != command:
                raise ValueError("Original Stop command identity changed.")

    def report_close_stop(self, proof: DeviceCloseEvidence) -> DeviceOperationReceipt:
        """Accept lifecycle evidence only through this dispatch's original bound Close."""
        with self._stop_lock:
            bound = self._stop_commands.get("close") == (
                proof.close_request_id,
                proof.binding_id,
                proof.source_generation,
            )
        if not bound or proof.device_id != self.device_id or self._accept_stop is None:
            return DeviceOperationReceipt("rejected")
        receipt = self._accept_stop(self._operation, proof)
        if receipt.disposition == "pending":
            return DeviceOperationReceipt("temporary_failure")
        if receipt.disposition not in {"applied", "duplicate"} or receipt.record is None:
            return DeviceOperationReceipt("rejected")
        return DeviceOperationReceipt(
            "accepted" if receipt.disposition == "applied" else "duplicate",
            capability_result_from_record(receipt.record),
        )

    def report_verified_stop(self, proof: DeviceStopEvidence) -> DeviceOperationReceipt:
        """Preserve the sealed result and submit only a separately registered stop command."""
        with self._stop_lock:
            bound = (
                proof.stop_request_id,
                proof.binding_id,
                proof.source_generation,
            ) in self._stop_commands.values()
        if not bound or self._accept_stop is None:
            return DeviceOperationReceipt("rejected")
        receipt = self._accept_stop(self._operation, proof)
        if receipt.disposition == "pending":
            return DeviceOperationReceipt("temporary_failure")
        if receipt.disposition not in {"applied", "duplicate"} or receipt.record is None:
            return DeviceOperationReceipt("rejected")
        return DeviceOperationReceipt(
            "accepted" if receipt.disposition == "applied" else "duplicate",
            capability_result_from_record(receipt.record),
            proof.final_revision,
        )

    def report(self, result: CapabilityResult) -> DeviceOperationReceipt:
        """Commit final evidence on the original record even after ordinary revocation."""
        if result.operation_id != self._operation.operation_id:
            return DeviceOperationReceipt("rejected")
        update = _operation_status_update_from_device_result(result, operation=self._operation)
        try:
            transition = self._accept_update(update)
            accepted = transition.record
            if transition.disposition in {"conflict", "rejected"}:
                return DeviceOperationReceipt("rejected")
            if transition.disposition == "pending" or accepted is None:
                return DeviceOperationReceipt("temporary_failure")
        except RuntimeContractError as error:
            if error.code in {
                "runtime.operation.update_conflict",
                "runtime.operation.invalid_update",
                "runtime.operation.not_pending",
            }:
                return DeviceOperationReceipt("rejected")
            raise
        source = accepted.source_evidence
        revision = source.revision if source else None
        statuses: dict[
            str, Literal["accepted", "duplicate", "superseded", "rejected", "temporary_failure"]
        ] = {
            "applied": "accepted",
            "duplicate": "duplicate",
            "stale": "superseded",
            "conflict": "rejected",
        }
        status = statuses[transition.disposition]
        if result.source_evidence is not None and source is not None:
            if source.revision > result.source_evidence.revision:
                status = "superseded"
            elif source != result.source_evidence:
                status = "rejected"
        if status in {"accepted", "duplicate", "superseded"}:
            with self._stop_lock:
                self._confirmed_record = accepted
        return DeviceOperationReceipt(status, capability_result_from_record(accepted), revision)

    @contextmanager
    def _work(self, purpose: Literal["read", "observation"]) -> Iterator[None]:
        with self._io_scope(self._operation, purpose) as permitted:
            if not permitted:
                raise RuntimeContractError(
                    "device.context.work_denied", "Runtime has sealed operation callback work."
                )
            yield


class _ContextObservations:
    """Short-lived observation handle with admission deferred to each actual write."""

    def __init__(self, context: RuntimeDeviceOperationContext) -> None:
        self._context = context
        self._closed = False

    def report(self, observation: Observation) -> ObservationReceipt:
        """Write through the original operation's Runtime-owned entity authority."""
        if self._closed:
            raise RuntimeContractError(
                "device.context.observations_closed", "Observation handle is closed."
            )
        return self._context.record_observation(observation)

    def authorities(self) -> tuple[ObservationAuthority, ...]:
        """Obtain trusted original grants through the Operation's current admission gate."""
        if self._closed:
            raise RuntimeContractError(
                "device.context.observations_closed", "Observation handle is closed."
            )
        return self._context.observation_authorities()

    def close(self) -> None:
        """Seal this observation handle without closing final report authority."""
        self._closed = True


def capability_result_from_record(record: OperationRecord) -> CapabilityResult:
    """Project the original accepted record without inventing a source watermark."""
    error = record.error
    if record.ref.status == "failed" and error is None:
        error = StructuredError(
            "device.operation.outcome_unknown", "Operation outcome is not fully reported."
        )
    return CapabilityResult(
        record.ref.status,
        record.ref.operation_id,
        result=record.result,
        progress=record.progress,
        error=error,
        outcome=record.outcome,
        updated_at=record.ref.updated_at,
        stop_confirmed=record.stop_confirmed,
        source_evidence=record.source_evidence,
    )


def create_device_operation_context(
    operation: OperationRef,
    request: CapabilityRequest,
    world_state: ScopedWorldStateReader,
    observations: ObservationSink,
    *,
    scope: _RunDeviceScope,
    io_scope: OperationIOScope,
    diagnostics: RuntimeDiagnostics | None = None,
) -> DeviceOperationContext:
    """Freeze authority for the original selected physical dispatch identity.

    The immutable caller retains the original request/context handle.
    Unknown observation authority fails closed instead of copying guessed fields.
    """
    if not isinstance(observations, RuntimeObservationSink):
        raise RuntimeContractError(
            "device.context.observation_authority_missing",
            "Generic dispatch requires a Runtime-owned observation scope.",
        )
    context = RuntimeDeviceOperationContext(
        operation,
        request,
        world_state,
        observations,
        io_scope=io_scope,
        accept_update=scope.accept_update,
        accept_stop=scope.accept_stop,
        diagnostics=diagnostics,
    )
    return context
