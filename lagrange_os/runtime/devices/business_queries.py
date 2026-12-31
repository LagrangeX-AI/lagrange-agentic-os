"""Runtime-issued, one-shot physical inspection through an original retained binding."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from threading import Lock
from typing import TYPE_CHECKING, Literal, cast
from uuid import uuid4

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.operation_evidence import DeviceCloseEvidence, DeviceStopEvidence
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.device_api.contracts import (
    CapabilityExecutionContext,
    CapabilityRequest,
    CapabilityResult,
    DeviceOperationReceipt,
)
from lagrange_os.device_api.contracts.capabilities import (
    CapabilityExecutionState,
    CapabilityOutcome,
)
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatus,
    OperationStatusUpdate,
)
from lagrange_os.harness.recovery.business import BusinessRecoveryContext
from lagrange_os.harness.session.decision_groups import DecisionGroup, decision_action_id
from lagrange_os.harness.tools.contracts import ToolRequest, ToolResponse
from lagrange_os.harness.tools.device_queries import DeviceQueryRequest
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.devices.device_executor_adapter import RuntimeDeviceExecutorAdapter
from lagrange_os.runtime.devices.query_admission import (
    original_query_adapter,
    original_query_execution,
    read_device_query_context,
    require_ordinary_query_lane,
)
from lagrange_os.runtime.runs.children import create_child_run
from lagrange_os.world_state import (
    Observation,
    ObservationAuthority,
    ObservationReceipt,
    ObservationSink,
    WorldState,
)

if TYPE_CHECKING:
    from lagrange_os.runtime.operations.invocations import RuntimeInvocationResultPort


def _denied(message: str) -> RuntimeContractError:
    return RuntimeContractError("runtime.device_query.denied", message)


class RuntimeDeviceQueryPort:
    """Authorize one fixed read for an admitted read-only asynchronous Tool.

    The Tool Operation is the new query identity. Its canonical Action already
    retains source, Scene and generation inputs. Actual provider use is tracked
    independently of the original device call; no motion authority is issued.
    """

    def __init__(self, port: RuntimeInvocationResultPort, request: ToolRequest) -> None:
        self._port, self._request = port, request
        self._lock = Lock()
        self._submitted = False
        self._reply: ToolResponse | None = None
        self._physical: (
            tuple[RuntimeDeviceExecutorAdapter, CapabilityRequest, QueryOperationContext] | None
        ) = None

    def execute(self) -> ToolResponse:
        """Submit once through the retained physical and preserve all late query evidence.

        Invalid or stale admission returns a known refusal before I/O. Once
        claimed, repeated calls cannot make another physical Submit.
        """
        with self._lock:
            if self._submitted:
                return self._reply or self._response()
            self._submitted = True
        try:
            query = DeviceQueryRequest.from_payload(self._request.arguments)
            adapter = self._admit(query)
            request, context = self._prepare(query, adapter)
            lease = adapter.scope.control.devices.device_snapshot(adapter.device_id)
            if lease is None:
                raise _denied("Original physical binding is unavailable.")
            use = adapter.scope.control.resources.acquire_software_resources(
                lease.resource_ids, run_id=self._request.run_id
            )
        except (TypeError, ValueError, RuntimeContractError) as error:
            reply = ToolResponse(
                False, error=StructuredError("runtime.device_query.denied", str(error))
            )
            with self._lock:
                self._reply = reply
            return reply
        try:
            try:
                self._admit(query)
                operation_id = self._request.operation_id
                if operation_id is None or not adapter.scope.control.devices.claim_read_query(
                    self._port.ticket,
                    operation_id=operation_id,
                    device=lease,
                    concurrency=adapter.executor.read_query_spec(query.capability).concurrency,
                    source_operation=(query.source_run_id, query.source_operation_id),
                    use=use,
                ):
                    raise _denied("Original query dispatch or physical binding expired.")
            except RuntimeContractError as error:
                reply = ToolResponse(
                    False, error=StructuredError("runtime.device_query.denied", str(error))
                )
                with self._lock:
                    self._reply = reply
                return reply
            with self._lock:
                self._physical = adapter, request, context
            result = adapter.executor.execute_read_query(request, operation_context=context)
            context.report(result)
        finally:
            adapter.scope.control.resources.release_resources(use)
        return self._response()

    def _response(self) -> ToolResponse:
        return ToolResponse(success=True, operation_id=self._request.operation_id)

    def _admit(self, query: DeviceQueryRequest) -> RuntimeDeviceExecutorAdapter:
        port, request = self._port, self._request
        runtime, operation = port.runtime, port.operation
        local = runtime._control.snapshot(request.run_id)
        if (
            operation is None
            or operation.kind != "tool"
            or operation.operation_id != request.operation_id
            or operation.run_id != request.run_id
            or port.call_id != request.call_id
            or port.returned
            or port.ticket.generation != query.control_generation
            or local.root_run_id != query.root_run_id
            or local.generation != query.control_generation
            or local.closing
            or local.ending_requested
            or local.terminal is not None
            or runtime.scene_scope.scene_id != query.scene_id
            or runtime.scene_scope.scene_epoch != query.scene_epoch
        ):
            raise _denied("Query scope conflicts with the original Tool invocation.")
        group = self._require_tool()
        root = runtime._control.find_snapshot(query.root_run_id)
        if root is not None and not root.recovery_blocked:
            context = read_device_query_context(
                runtime, query.root_run_id, query.source_run_id, query.source_operation_id
            )
            require_ordinary_query_lane(runtime, request.run_id, group, query, context)
            return original_query_adapter(
                runtime, query.root_run_id, context.original_operation.ref
            )
        recovery = runtime.business_recovery_context(
            query.root_run_id, expected_generation=query.control_generation
        )
        self._require_source_lane(query, recovery, group)
        sources = [
            record
            for record in recovery.recovery_context.affected_operation_records
            if record.ref.run_id == query.source_run_id
            and record.ref.operation_id == query.source_operation_id
            and record.ref.kind == "device"
            and record.ref.device_id is not None
        ]
        if len(sources) != 1:
            raise _denied("Query source is not an original affected device Operation.")
        source = sources[0].ref
        owners = [
            call.request.control_handle
            for call in runtime._control.calls.device_query_invocations(source.run_id)
            if call.dispatched
            and call.request.run_id == source.run_id
            and call.request.operation_id == source.operation_id
            and call.request.device_id == source.device_id
            and call.request.dispatch_epoch == source.dispatch_epoch
        ]
        adapters = [getattr(owner, "provider", None) for owner in owners]
        if len(adapters) != 1 or not isinstance(adapters[0], RuntimeDeviceExecutorAdapter):
            raise _denied("Original physical invocation is unavailable or ambiguous.")
        adapter = adapters[0]
        self._source_execution(query, adapter, source)
        lease = runtime._control.devices.device_snapshot(adapter.device_id)
        if (
            lease is None
            or lease.run_id != query.root_run_id
            or lease.dispatch_epoch != source.dispatch_epoch
            or not adapter.is_connected()
            or runtime._device_resources.executor(adapter.device_id) is not adapter.executor
        ):
            raise _denied("Original physical binding changed or is disconnected.")
        if not runtime._control.execution_permitted(request.run_id) and not (
            port.group_id is not None
            and port.action_index is not None
            and runtime._control.diagnostic_action_permitted(
                request.run_id, decision_action_id(port.group_id, port.action_index)
            )
        ):
            raise _denied("Diagnostic query authority expired.")
        return adapter

    def _require_tool(self) -> DecisionGroup:
        port, request = self._port, self._request
        if port.group_id is None:
            raise _denied("Original query group is unavailable.")
        group = port.runtime._state_port.read_group(request.run_id, port.group_id)
        if (
            group is None
            or port.action_index is None
            or not 0 <= port.action_index < len(group.effective_decisions)
            or port.operation is None
            or port.operation.decision_group_id != group.group_id
            or port.operation.decision_index != port.action_index
        ):
            raise _denied("Original query Action is unavailable.")
        decision = group.effective_decisions[port.action_index]
        payload = decision.payload_mapping()
        if (
            decision.kind != "tool_call"
            or payload.get("tool_name") != request.tool_name
            or (payload.get("arguments") != request.arguments)
        ):
            raise _denied("Query inputs differ from the original admitted Action.")
        tools = port.runtime._components[request.run_id].tool_registry.list()
        if not any(
            tool.spec.name == request.tool_name
            and tool.spec.device_query
            and tool.spec.invocation_mode == "read_only"
            and tool.spec.result_mode == "async"
            for tool in tools
        ):
            raise _denied("Tool does not declare the restricted query contract.")
        return group

    def _require_source_lane(
        self, query: DeviceQueryRequest, recovery: BusinessRecoveryContext, group: DecisionGroup
    ) -> None:
        runtime = self._port.runtime
        run_id, visited = self._request.run_id, set()
        for _ in range(runtime._scene_profile.max_child_run_depth + 1):
            local = runtime._control.find_snapshot(run_id)
            if (
                run_id in visited
                or local is None
                or local.root_run_id != query.root_run_id
                or local.generation != query.control_generation
                or local.closing
                or local.ending_requested
                or local.terminal is not None
                or group.root_run_id != query.root_run_id
                or group.control_generation != query.control_generation
                or not group.governance_approved
            ):
                raise _denied("Original diagnostic ancestry is unavailable or conflicting.")
            visited.add(run_id)
            if run_id == query.root_run_id:
                self._require_root_lane(query, recovery, group)
                return
            run_id, group = self._parent_diagnostic_group(run_id)
        raise _denied("Original diagnostic ancestry exceeds the admitted depth.")

    def _parent_diagnostic_group(self, run_id: str) -> tuple[str, DecisionGroup]:
        runtime, port = self._port.runtime, self._port.runtime._state_port
        try:
            registration = port.read_registration(run_id)
            request = registration.delegate
            if (
                not runtime._control.is_diagnostic_run(run_id)
                or request is None
                or request.child_run_id != run_id
                or registration.header.run_id != run_id
                or registration.header.parent_run_id != request.parent_run_id
                or registration.header.trigger_action_id != request.trigger_action_id
                or request.grants
                or create_child_run(runtime, request) != run_id
            ):
                raise _denied("Original diagnostic delegation is unavailable or conflicting.")
            operation = port.read_operation(request.parent_run_id, run_id)
            if operation is None:
                raise _denied("Original diagnostic delegation Operation is unavailable.")
            ref = operation.ref
            group = (
                port.read_group(request.parent_run_id, ref.decision_group_id)
                if ref.decision_group_id is not None
                else None
            )
            if (
                ref.run_id != request.parent_run_id
                or ref.operation_id != run_id
                or ref.status != "pending"
                or group is None
                or ref.decision_index not in group.dispatch_started
            ):
                raise _denied("Original diagnostic delegation has no matching live claim.")
            return request.parent_run_id, group
        except KeyError as error:
            raise _denied("Original diagnostic delegation evidence is missing.") from error

    def _require_root_lane(
        self, query: DeviceQueryRequest, recovery: BusinessRecoveryContext, group: DecisionGroup
    ) -> None:
        lanes = [
            lane
            for lane in recovery.diagnostic_lanes
            if any(original.group_id == group.group_id for original in lane.groups)
        ]
        if lanes:
            if len(lanes) != 1 or (
                lanes[0].source_kind,
                lanes[0].source_run_id,
                lanes[0].source_operation_id,
            ) != ("device_operation", query.source_run_id, query.source_operation_id):
                raise _denied("Original diagnostic lane does not authorize this device source.")
            return
        record = (
            self._port.runtime._state_port.read_proposal(query.root_run_id, group.iteration_id)
            if group.iteration_id is not None
            else None
        )
        actual = record.actual_input if record is not None else None
        output = record.candidate_output if record is not None else None
        context = actual.get("business_recovery_context") if isinstance(actual, Mapping) else None
        if (
            record is None
            or record.status != "accepted"
            or record.accepted_at is None
            or record.group_id != group.group_id
            or record.control_generation != group.control_generation
            or record.decisions != group.decisions
            or not isinstance(output, Mapping)
            or "decisions" not in output
            or any(key.startswith("source_") for key in output)
            or not isinstance(context, Mapping)
            or (
                context.get("root_run_id"),
                context.get("scene_id"),
                context.get("scene_epoch"),
                context.get("control_generation"),
            )
            != (query.root_run_id, query.scene_id, query.scene_epoch, query.control_generation)
        ):
            raise _denied("Original query has neither a matching device lane nor legacy authority.")

    def _source_execution(
        self,
        query: DeviceQueryRequest,
        adapter: RuntimeDeviceExecutorAdapter,
        source: OperationRef | None = None,
    ) -> CapabilityExecutionContext:
        source = source or adapter.operation
        if (
            source is None
            or source.run_id != query.source_run_id
            or source.operation_id != query.source_operation_id
        ):
            raise _denied("Original physical execution identity is unavailable or conflicting.")
        return original_query_execution(query.root_run_id, source, adapter)

    def _prepare(
        self, query: DeviceQueryRequest, adapter: RuntimeDeviceExecutorAdapter
    ) -> tuple[CapabilityRequest, QueryOperationContext]:
        source = self._source_execution(query, adapter)
        assert self._port.operation is not None and self._port.group_id is not None
        assert self._port.action_index is not None
        execution = CapabilityExecutionContext(
            query.root_run_id,
            self._request.run_id,
            decision_action_id(self._port.group_id, self._port.action_index),
            self._port.operation.operation_id,
            source.dispatch_epoch,
        )
        context = QueryOperationContext(self, query, adapter, execution)
        timeout = min(
            query.timeout_s or 15,
            self._request.timeout_s or 15,
        )
        request = CapabilityRequest(
            query.capability,
            timeout_s=timeout,
            idempotency_key=self._port.operation.operation_id,
            execution=execution,
        )
        request = adapter.executor.prepare_read_query(
            request, source_operation_id=source.operation_id
        )
        return request, context

    def get_operation(self) -> OperationStatusUpdate:
        """Recover only the original submitted query using its fixed provider and context."""
        with self._lock:
            physical = self._physical
        if physical is None:
            raise _denied("No original device query was submitted.")
        adapter, request, context = physical
        lease = adapter.scope.control.devices.device_snapshot(adapter.device_id)
        if (
            lease is None
            or lease.run_id != context.execution.root_run_id
            or lease.dispatch_epoch != context.execution.dispatch_epoch
            or self._port.runtime._device_resources.executor(adapter.device_id)
            is not adapter.executor
        ):
            raise _denied("Original query binding is unavailable.")
        use = adapter.scope.control.resources.acquire_software_resources(
            lease.resource_ids, run_id=self._request.run_id
        )
        try:
            result = adapter.executor.get_operation(
                context.execution.operation_id,
                world_state=self._port.runtime._components[self._request.run_id].world_state_reader,
                observations=_NoQueryObservations(),
                request=request,
                operation_context=context,
            )
            context.report(result)
        finally:
            adapter.scope.control.resources.release_resources(use)
        canonical = self._port.runtime._state_port.read_operation(
            self._request.run_id, context.execution.operation_id
        )
        if canonical is None:
            raise _denied("Original query evidence is not confirmed.")
        return OperationStatusUpdate(
            canonical.ref.run_id,
            canonical.ref.operation_id,
            "tool",
            canonical.ref.status,
            result=canonical.result,
            progress=canonical.progress,
            error=canonical.error,
            source_evidence=canonical.source_evidence,
            updated_at=canonical.ref.updated_at,
        )


class QueryOperationContext:
    """Keep query-only identity and result reporting without observation or Stop authority."""

    def __init__(
        self,
        port: RuntimeDeviceQueryPort,
        query: DeviceQueryRequest,
        adapter: RuntimeDeviceExecutorAdapter,
        execution: CapabilityExecutionContext,
    ) -> None:
        self._port, self._query, self._adapter = port, query, adapter
        self._execution = execution
        self._context_id = uuid4().hex

    @property
    def context_id(self) -> str:
        """Return this query's opaque Runtime-issued context identity."""
        return self._context_id

    @property
    def execution(self) -> CapabilityExecutionContext:
        """Return the new Tool Operation identity on the original binding epoch."""
        return self._execution

    @property
    def read_only_query(self) -> bool:
        """Identify this restricted query while retaining its lack of Stop authority."""
        return True

    @property
    def device_id(self) -> str:
        """Return only the device named by the original affected Operation."""
        return self._adapter.device_id

    @property
    def trace_context(self) -> Mapping[str, str]:
        """Retain the current query's diagnostic scope, independent of authority."""
        return {}

    def get_world_state(self) -> WorldState:
        """Reject reverse world reads; this authority permits a fixed device read only."""
        raise _denied("Physical inspection cannot read arbitrary world state.")

    def observations(self) -> ObservationSink:
        """Expose no sampling grants when the existing physical registers its query."""
        return _NoQueryObservations()

    def bind_stop_request(
        self,
        kind: Literal["cancel", "close"],
        request_id: str,
        binding_id: str,
        source_generation: str,
    ) -> None:
        """Allow binding cleanup bookkeeping without issuing any Stop-proof authority."""

    def report_close_stop(self, proof: DeviceCloseEvidence) -> DeviceOperationReceipt:
        """Reject lifecycle proof on a query-only context."""
        return DeviceOperationReceipt("rejected")

    def report_verified_stop(self, proof: DeviceStopEvidence) -> DeviceOperationReceipt:
        """Reject original-operation Stop proof on a query-only context."""
        return DeviceOperationReceipt("rejected")

    def report(self, result: CapabilityResult) -> DeviceOperationReceipt:
        """Persist original query evidence only; never update the source device Operation."""
        with self._port._lock:
            physical = self._port._physical
        if physical is None or physical[2] is not self:
            return DeviceOperationReceipt("rejected")
        if result.operation_id != self.execution.operation_id:
            return DeviceOperationReceipt("rejected")
        port = self._port._port
        assert port.operation is not None
        status = _tool_status(result)
        update = OperationStatusUpdate(
            self.execution.run_id,
            self.execution.operation_id,
            "tool",
            status,
            result={
                "device_query": {
                    "request": to_json_dict(self._query),
                    "parameters": dict(physical[1].params),
                    "execution": to_json_dict(self.execution),
                    "device_id": self.device_id,
                    "result": to_json_dict(result),
                }
            },
            error=result.error,
            source_evidence=(
                replace(result.source_evidence, stop_confirmed=None)
                if result.source_evidence is not None
                else None
            ),
            updated_at=result.updated_at,
        )
        from lagrange_os.runtime.operations.status_updates import report_operation_status

        successful_read = (
            result.state == "succeeded"
            and result.outcome == "complete"
            and result.source_evidence is not None
            and result.source_evidence.terminal_confirmed is True
            and result.source_evidence.no_physical_effect is True
        )
        receipt = report_operation_status(
            port.runtime,
            update,
            call_id=port.call_id,
            query_read=port.operation if successful_read else None,
        )
        port.record_reported_receipt(receipt)
        if receipt.disposition == "pending":
            return DeviceOperationReceipt("temporary_failure")
        if receipt.disposition not in {"applied", "duplicate", "stale"}:
            return DeviceOperationReceipt("rejected")
        if receipt.record is None:
            return DeviceOperationReceipt("temporary_failure")
        canonical = _query_result(receipt.record)
        return DeviceOperationReceipt(
            "accepted" if receipt.disposition == "applied" else "duplicate",
            canonical,
            canonical.source_evidence.revision if canonical.source_evidence is not None else None,
        )


def _tool_status(result: CapabilityResult) -> OperationStatus:
    if result.state in {"pending", "running"}:
        return "pending"
    if result.state in {"unknown", "timed_out"}:
        return "unknown"
    if result.state == "succeeded":
        return "succeeded"
    return "cancelled" if result.state == "cancelled" else "failed"


def _query_result(record: OperationRecord) -> CapabilityResult:
    query = cast(Mapping[str, object], record.result["device_query"])
    raw = cast(Mapping[str, object], query["result"])
    return CapabilityResult(
        state=cast(CapabilityExecutionState, raw["state"]),
        operation_id=record.ref.operation_id,
        result=cast(Mapping[str, object], raw.get("result", {})),
        progress=cast(Mapping[str, object], raw.get("progress", {})),
        error=record.error,
        outcome=cast(CapabilityOutcome | None, raw.get("outcome")),
        stop_confirmed=cast(bool | None, raw.get("stop_confirmed")),
        updated_at=record.ref.updated_at,
        source_evidence=(
            replace(
                record.source_evidence,
                stop_confirmed=cast(
                    bool | None,
                    cast(Mapping[str, object], raw["source_evidence"]).get("stop_confirmed"),
                ),
            )
            if record.source_evidence is not None
            else None
        ),
    )


class _NoQueryObservations:
    def authorities(self) -> tuple[ObservationAuthority, ...]:
        return ()

    def report(self, observation: Observation) -> ObservationReceipt:
        raise _denied("Device queries cannot publish world observations.")

    def close(self) -> None:
        pass
