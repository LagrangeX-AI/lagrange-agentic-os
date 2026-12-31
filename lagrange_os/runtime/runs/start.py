"""Original Run intake: canonical registration, external ACK, one factory, start ACK."""

from __future__ import annotations

from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from threading import get_ident
from typing import TYPE_CHECKING, Iterator, Literal

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.extensions.interfaces import ExtensionResourceOwner
from lagrange_os.harness.devices.contracts import DeviceCapabilityGrant
from lagrange_os.harness.loop.interfaces import AgentLoop
from lagrange_os.harness.observability.execution_reporting import run_started_record
from lagrange_os.harness.orchestration.sub_agents import DelegateRequest
from lagrange_os.harness.session.facts import RunChanges, RunHeader, SetMetadata, SetRunOutcome
from lagrange_os.harness.session.reporting import ExecutionStatusRecord
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunHandle, RunResult, RunSpec
from lagrange_os.harness.session.run_controls import RunControls
from lagrange_os.harness.session.state_port import RunRevisionConflict
from lagrange_os.runtime.composition.composition_root import (
    CompositionRoot,
    HarnessComponents,
    _RunCompositionScope,
)
from lagrange_os.runtime.contracts.errors import (
    RootSlotOccupied,
    RunStartNotAdmitted,
    RuntimeContractError,
)
from lagrange_os.runtime.contracts.execution import RunRegistrationPending
from lagrange_os.runtime.control import ConstructionTicket
from lagrange_os.runtime.execution_records.registration import RuntimeEntitySelector
from lagrange_os.runtime.extensions import ExtensionActivator
from lagrange_os.runtime.external_calls import ExternalCallFailed
from lagrange_os.runtime.operations.controls import control_operation
from lagrange_os.runtime.operations.invocations import (
    bind_device_operation,
    computation_scope,
    dispatch_scope,
    execution_scope,
    notify_invocation_return,
    observation_scope,
    planning_scope,
    resource_scope,
)
from lagrange_os.runtime.operations.status_updates import receive_device_stop
from lagrange_os.runtime.profiles.profile import RuntimeProfile
from lagrange_os.runtime.recovery.fences import prepare_physical_guard
from lagrange_os.runtime.runs.cancellation import (
    handle_run_authority_invalidated,
    is_run_authority_valid,
)
from lagrange_os.runtime.runs.device_evidence import (
    accept_device_update,
    device_operation_io_scope,
    read_device_record,
)
from lagrange_os.runtime.runs.registration import (
    confirm_registration,
    report_uninitialized_run,
    retry_pending_registration,
)
from lagrange_os.runtime.runs.wake import sync_wake
from lagrange_os.runtime.storage import contracts as storage
from lagrange_os.runtime.world_state import RuntimeObservationSink
from lagrange_os.world_state import ObservationSink

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


@dataclass(frozen=True)
class _RunInitialization:
    run_id: str
    parent_run_id: str | None = None
    agent_loop: AgentLoop | None = None
    child_loop_source_extension_id: str | None = None
    allowed_tool_names: tuple[str, ...] | None = None
    allowed_sub_agent_names: tuple[str, ...] | None = None
    device_grants: tuple[DeviceCapabilityGrant, ...] | None = None


def make_registration(
    runtime: AgentRuntime,
    spec: RunSpec | None,
    run_id: str,
    *,
    parent_run_id: str | None = None,
    trigger_action_id: str | None = None,
    max_iterations: int | None = None,
    delegate: DelegateRequest | None = None,
) -> storage.RunRegistration:
    """Freeze the accepted request/configuration before any external registration or factory."""
    profile = runtime._scene_profile
    return storage.RunRegistration(
        RunHeader(
            run_id,
            "created",
            0,
            profile.name,
            profile.execution_mode,
            parent_run_id=parent_run_id,
            trigger_action_id=trigger_action_id,
            controls=_controls_for_run(
                profile, parent_run_id=parent_run_id, max_iterations=max_iterations
            ),
        ),
        spec,
        now_iso(),
        RunResult(run_id, "created"),
        delegate=delegate,
    )


def start_root_run(
    runtime: AgentRuntime, spec: RunSpec, *, execution_generation: int = 1
) -> RunHandle:
    """Admit one original root; routing is checked even for historical idempotent replay."""
    _validate_run_spec(spec)
    if type(execution_generation) is not int or execution_generation < 1:
        raise ValueError("The execution generation must be a positive integer.")
    if not runtime.scene_scope.matches(spec.scene_id, spec.scene_epoch):
        raise RunStartNotAdmitted(
            "runtime.scene.scope_mismatch", "RunSpec does not address this Scene epoch."
        )
    if spec.profile != runtime.scene_profile_name:
        raise RunStartNotAdmitted(
            "runtime.scene.profile_mismatch", "RunSpec does not name the fixed Scene profile."
        )
    try:
        runtime._dispatcher.ensure_open()
    except RuntimeContractError as error:
        if error.code == "runtime.closed" and _original_root_id(runtime, spec) is None:
            raise RunStartNotAdmitted(error.code, str(error)) from error
        raise
    runtime.ensure_runtime_registered()
    previous = _original_root_id(runtime, spec)
    if previous is not None:
        return resume_root_start(runtime, previous)
    if not runtime._execution_report_delivery.prepare_business():
        runtime._execution_report_delivery.notify()
        raise RuntimeContractError(
            "runtime.execution_reports.backpressure",
            "Original report responsibility prevents new admission.",
        )
    run_id = runtime._new_run_id()
    try:
        owner = runtime._control.reserve_root_slot(
            run_id,
            key=spec.idempotency_key,
            digest=_idempotency_identity(spec),
            generation=execution_generation,
            timeout_s=runtime._scene_profile.call_timeout_s,
        )
    except RuntimeError as error:
        raise RunStartNotAdmitted("runtime.closed", "AgentRuntime admission is closed.") from error
    if owner is not None:
        previous = _original_root_id(runtime, spec)
        if previous is not None:
            return resume_root_start(runtime, previous)
        raise RootSlotOccupied(partial(runtime._control.subscribe_root_release, owner))
    try:
        # Another writer may have committed and retired between the initial
        # lookup and this reservation. Keep the serialization local to this slot.
        previous = _original_root_id(runtime, spec)
        if previous is None:
            runtime._state_port.register(make_registration(runtime, spec, run_id))
    finally:
        runtime._control.release_root_reservation(run_id)
    return resume_root_start(runtime, previous or run_id)


def _original_root_id(runtime: AgentRuntime, spec: RunSpec) -> str | None:
    if spec.idempotency_key is None:
        return None
    previous = runtime._state_port.find_root_by_idempotency_key(spec.idempotency_key)
    if previous is None:
        return None
    assert previous.spec is not None
    if _idempotency_identity(previous.spec) != _idempotency_identity(spec):
        raise RuntimeContractError(
            "runtime.idempotency.conflict", "Original retry key has different Run content."
        )
    return previous.header.run_id


def resume_root_start(
    runtime: AgentRuntime, run_id: str, *, running_record_id: str | None = None
) -> RunHandle:
    """Resume only the retained intake and verify its identified running gate on request."""
    if running_record_id is not None:
        _require_running_ack(runtime, run_id, running_record_id)
    local = runtime._control.find_snapshot(run_id)
    if local is not None and not local.execution_admitted:
        runtime._work.submit("start", run_id).result()
        local = runtime._control.find_snapshot(run_id)
        if local is not None and not local.execution_admitted:
            _raise_pending_start(runtime, run_id)
    return _read_started_run(runtime, run_id, wait=True)


def _require_running_ack(runtime: AgentRuntime, run_id: str, record_id: str) -> None:
    reference = storage.OriginalRef(record_id, 1, run_id)
    stored = runtime._state_port._read(run_id, storage.ReadOriginal(reference)).value
    if stored is not None:
        record = stored.payload if isinstance(stored, storage.OriginalRecord) else None
        if not isinstance(record, ExecutionStatusRecord) or (
            record.record_id,
            record.run_id,
            record.status,
        ) != (record_id, run_id, "running"):
            raise RuntimeContractError(
                "runtime.run.start_receipt_mismatch", "Expected this Run's original running report."
            )
        receipt = runtime._execution_report_delivery.receipt(reference)
        if receipt is not None:
            if receipt.status == "confirmed":
                return
            if receipt.status == "rejected":
                assert receipt.error is not None
                raise RuntimeContractError(
                    "runtime.registration.rejected",
                    f"Original running report rejected: {receipt.error.code}: "
                    f"{receipt.error.message}",
                )
    raise RunRegistrationPending(run_id=run_id, request_id=record_id, awaiting_delivery=True)


def _read_started_run(runtime: AgentRuntime, run_id: str, *, wait: bool) -> RunHandle:
    """Observe the completed intake's existing progression without requesting another turn."""
    local = runtime._control.find_snapshot(run_id)
    progression = local.progression if local is not None else None
    if wait and progression is not None and isinstance(progression.handle, Future):
        if runtime._control.is_owned_thread(get_ident()):
            raise RunRegistrationPending(run_id=run_id, request_id=f"{run_id}:first-step")
        return progression.handle.result()
    try:
        return read_run_handle(runtime, run_id)
    except RuntimeContractError as error:
        if error.code != "runtime.run.start_rejected":
            raise
        facts = runtime._state_port.read_facts(run_id, allow_unactivated=True)
        original_error = facts.result.error if facts.result is not None else None
        if original_error is not None:
            raise RuntimeContractError(original_error.code, original_error.message) from None
        raise


def read_run_handle(runtime: AgentRuntime, run_id: str) -> RunHandle:
    """Project stable metadata from the original registration and actual activation facts."""
    original = runtime._state_port.read_registration(run_id)
    snapshot_id: str | None
    components = runtime._components.get(run_id)
    if components is not None:
        # Publication follows the confirmed one-time activation. A peer write to
        # the live Header cannot change the activation identity of this Run.
        snapshot_id = components.extension_snapshot.snapshot_id
    else:
        # A committed child registration is visible before its local activation.
        facts = runtime._state_port.read_facts(run_id, allow_unactivated=True)
        snapshot_id = facts.control.extension_snapshot_id
        if snapshot_id is None:
            if facts.control.status in TERMINAL_RUN_STATUSES:
                raise RuntimeContractError(
                    "runtime.run.start_rejected", "The original Run ended before activation."
                )
            raise RunRegistrationPending(run_id=run_id, request_id=f"{run_id}:register")
    return RunHandle(
        run_id,
        original.header.profile,
        original.header.execution_mode,
        original.created_at,
        snapshot_id,
    )


def _raise_pending_start(runtime: AgentRuntime, run_id: str) -> None:
    from lagrange_os.runtime.runs.terminal import TerminalRequest

    request = runtime._control.end_request(run_id)
    if isinstance(request, TerminalRequest) and request.result.error is not None:
        error = request.result.error
        raise RuntimeContractError(error.code, error.message) from None
    facts = runtime._state_port.read_facts(run_id)
    if facts.header.status in TERMINAL_RUN_STATUSES:
        terminal_error = facts.result.error if facts.result is not None else None
        if terminal_error is not None:
            raise RuntimeContractError(terminal_error.code, terminal_error.message) from None
        raise RuntimeContractError("runtime.run.start_terminal", "The original Run ended.")
    record_id = facts.header.metadata.get("running_record_id")
    if isinstance(record_id, str):
        raise RunRegistrationPending(run_id=run_id, request_id=record_id, awaiting_delivery=True)
    raise RunRegistrationPending(run_id=run_id, request_id=f"{run_id}:register")


def advance_start(runtime: AgentRuntime, run_id: str) -> None:
    """Advance one admitted startup event using the canonical original and real factory scope."""
    local = runtime._control.find_snapshot(run_id)
    if local is None or local.execution_admitted or local.terminal_committed:
        return
    if local.closing or local.ending_requested:
        if local.root_run_id == run_id:
            try:
                confirm_registration(runtime, run_id)
            except RuntimeContractError:
                if retry_pending_registration(runtime, run_id):
                    return
        if local.ending_requested:
            from lagrange_os.runtime.runs.cleanup import resume_run_cleanup

            resume_run_cleanup(runtime, run_id)
        else:
            _fail_start(runtime, run_id, "runtime.run.start_sealed", "Run admission was sealed.")
        return
    try:
        registration = runtime._state_port.read_registration(run_id)
        if registration.delegate is not None:
            from lagrange_os.runtime.runs.spawn import pending_spawns

            # Registration ACKs do not transfer the parent's original spawn intake.
            if any(
                entry.message.target_run_id == run_id
                for entry in pending_spawns(
                    runtime._state_port, registration.delegate.parent_run_id
                )
            ):
                return
        else:
            confirm_registration(runtime, run_id)
        authority = runtime._control.snapshot(run_id)
        if authority.closing or authority.ending_requested:
            raise RuntimeContractError("runtime.run.start_sealed", "Run admission was sealed.")
        if run_id not in runtime._components:
            _construct_once(runtime, registration)
        if registration.delegate is not None:
            from lagrange_os.runtime.runs.children import start_child_timeout

            start_child_timeout(runtime, registration.delegate)
        acknowledge_run_start(runtime, run_id)
        sync_wake(runtime, run_id)
        completion: Future[RunHandle] = Future()
        progression = runtime._control.admit_execution(run_id, handle=completion)
        if progression is None:
            raise RuntimeContractError("runtime.run.start_sealed", "Run admission was sealed.")
    except RunRegistrationPending as error:
        if not error.awaiting_delivery:
            retry_pending_registration(runtime, run_id)
        return
    except RunRevisionConflict:
        return
    except (ExternalCallFailed, RuntimeContractError) as error:
        if error.code == "runtime.registration.invalid_response":
            retry_pending_registration(runtime, run_id)
            raise
        message = error.neutral_message if isinstance(error, ExternalCallFailed) else str(error)
        _fail_start(runtime, run_id, error.code, message)
        return
    except BaseException as error:
        _fail_start(
            runtime,
            run_id,
            "runtime.run.initialization_failed",
            f"Run initialization failed ({type(error).__name__}).",
        )
        if not isinstance(error, Exception):
            raise
        return
    if runtime._hooks is not None:
        runtime._hooks.started(run_id)
    runtime._append_event(run_id, "run_started", {})
    runtime._dispatcher.submit_reserved(progression, wait=False)
    runtime._control.notify_activation(run_id)


def _construct_once(runtime: AgentRuntime, registration: storage.RunRegistration) -> None:
    run_id = registration.header.run_id
    request = registration.delegate
    spec = registration.spec
    owner = ExtensionResourceOwner("run", run_id)
    resources = runtime._extension_resources.resource_ids(
        ExtensionResourceOwner("runtime", runtime.runtime_instance_id)
    )
    if request is not None:
        resources += runtime._extension_resources.resource_ids(
            ExtensionResourceOwner("run", request.parent_run_id)
        )
    construction = runtime._extension_resources.begin(
        owner, f"{run_id}:construct", resource_ids=tuple(dict.fromkeys(resources))
    )
    try:
        runtime._extension_resources.enter(construction)
        if request is None:
            initialization = _RunInitialization(run_id)
        else:
            from lagrange_os.runtime.runs.children import child_initialization, derive_child_spec

            spec = derive_child_spec(runtime, registration)
            initialization = child_initialization(runtime, request, spec, construction)
        assert spec is not None
        components = compose_run(runtime, registration, initialization, construction, spec=spec)
    finally:
        finished = runtime._extension_resources.finish(construction)
    if not finished.publish:
        raise RuntimeContractError(
            "runtime.run.start_sealed", "Run authority changed before factory publication."
        )
    occurred_at = now_iso()
    while True:
        try:
            runtime._state_port.publish_activation(
                components.extension_snapshot, occurred_at=occurred_at
            )
            break
        except RunRevisionConflict:
            continue
    runtime._components[run_id] = components
    _register_diagnostics(runtime, run_id)


def compose_run(
    runtime: AgentRuntime,
    registration: storage.RunRegistration,
    initialization: _RunInitialization,
    construction: ConstructionTicket,
    *,
    spec: RunSpec,
) -> HarnessComponents:
    """Compose actual plugins under the original entered factory reservation."""
    plan = ExtensionActivator(runtime._registry).activate(
        run_id=registration.header.run_id,
        profile=runtime._scene_profile,
        runtime_snapshot_id=runtime.runtime_extension_snapshot().snapshot_id,
        resolved=runtime._resolved_extensions,
    )
    return CompositionRoot(
        diagnostics=runtime._diagnostics,
        device_resources=runtime._device_resources,
        device_projection=runtime._device_projection,
        extension_resources=runtime._extension_resources,
        observation_sink_factory=partial(_run_observation_sink, runtime, initialization.run_id),
    ).create(
        plan=plan,
        world_state_service=runtime._world_state_service,
        run_spec=spec,
        device_profiles_by_extension_id=runtime._device_profiles_by_extension_id,
        create_child_run=runtime._create_child_run,
        scope=_composition_scope(runtime, initialization, construction),
    )


def acknowledge_run_start(runtime: AgentRuntime, run_id: str) -> None:
    """Persist running with its original and require external confirmation only for the root."""
    record_id = runtime._state_port._writer.call(run_id, partial(_publish_running, runtime, run_id))
    runtime._execution_report_delivery.notify(run_id)
    if runtime._control.parent_run_id(run_id) is None:
        _require_running_ack(runtime, run_id, record_id)


def _publish_running(runtime: AgentRuntime, run_id: str) -> str:
    facts = runtime._state_port.read_facts(run_id)
    if facts.header.status in TERMINAL_RUN_STATUSES:
        raise RuntimeContractError(
            "runtime.run.start_terminal", "The original Run became terminal."
        )
    original_id = facts.header.metadata.get("running_record_id")
    if isinstance(original_id, str):
        return original_id
    if facts.header.status != "created":
        raise RuntimeContractError(
            "runtime.run.start_receipt_missing", "Running state lacks its original start report."
        )
    occurred_at = now_iso()
    record = run_started_record(
        run_id=run_id,
        source_sequence=facts.revision + 2,
        created_at=occurred_at,
        metadata={
            "output": {},
            "evaluation_input": facts.header.evaluation_input,
            "terminal_world": facts.header.terminal_world,
        },
    )
    runtime._state_port._apply(
        run_id,
        RunChanges(
            (
                SetMetadata({**facts.header.metadata, "running_record_id": record.record_id}),
                SetRunOutcome("running"),
            ),
            occurred_at,
        ),
        expected_revision=facts.revision,
        capture=False,
        loaded_facts=facts,
    )
    return record.record_id


def _fail_start(runtime: AgentRuntime, run_id: str, code: str, message: str) -> None:
    local = runtime._control.find_snapshot(run_id)
    if local is None or local.terminal_committed:
        return
    # A constructor can lose publication to an ancestor cancellation/recovery
    # before the descendant receives its own terminal request.
    status: Literal["cancelled", "failed"] = "cancelled" if local.blocked else "failed"
    report_uninitialized_run(
        runtime, run_id, status=status, error=StructuredError(code, message, source="runtime")
    )
    runtime._control.notify_activation(run_id)


def _controls_for_run(
    profile: RuntimeProfile, *, parent_run_id: str | None, max_iterations: int | None
) -> RunControls:
    controls = replace(
        profile.run_controls(), max_iterations=max_iterations or profile.max_iterations
    )
    if parent_run_id is None:
        return controls
    return replace(
        controls,
        decision=replace(
            controls.decision,
            allowed_kinds=tuple(
                kind for kind in controls.decision.allowed_kinds if kind != "select_entity"
            ),
        ),
    )


def _composition_scope(
    runtime: AgentRuntime, initialization: _RunInitialization, construction: ConstructionTicket
) -> _RunCompositionScope:
    run_id, parent = initialization.run_id, initialization.parent_run_id
    root_id = runtime._control.snapshot(run_id).root_run_id

    selector = RuntimeEntitySelector(
        runtime._execution_records,
        partial(is_run_authority_valid, runtime, run_id),
        lambda error: handle_run_authority_invalidated(
            runtime, run_id=run_id, owning_root_run_id=root_id, error=error
        ),
    )

    def runtime_revision() -> int:
        revision = runtime._state_port._read(None, storage.ReadRuntime()).revision
        if revision is None:
            raise RuntimeContractError(
                "runtime.storage.not_adopted", "Runtime facts must be adopted before composition."
            )
        return revision

    return _RunCompositionScope(
        checkpoint_gate=runtime._hooks,
        is_child=parent is not None,
        state_port=runtime._state_port,
        control=runtime._control,
        construction=construction,
        execution_scope=partial(execution_scope, runtime, run_id),
        dispatch_scope=partial(dispatch_scope, runtime, run_id),
        computation_scope=partial(computation_scope, runtime, run_id),
        planning_scope=partial(planning_scope, runtime, run_id),
        resource_scope=partial(resource_scope, runtime, run_id),
        observation_scope=partial(observation_scope, runtime, run_id),
        terminal_read_scope=partial(_terminal_read_scope, runtime, run_id),
        world_state_scope=(root_id, runtime.scene_scope.scene_id, runtime.scene_scope.scene_epoch),
        entity_selector=selector,
        control_operation=partial(control_operation, runtime, run_id),
        sync_wake=partial(sync_wake, runtime, run_id),
        can_dispatch=runtime._can_dispatch,
        notify_record_delivery=runtime._execution_report_delivery.notify,
        prepare_execution_reports=runtime._execution_report_delivery.prepare_business,
        source_revisions=lambda key: tuple(
            (member, runtime._state_port.read_control(member).state_revision)
            for member in runtime._control.run_ids()
            if runtime._control.is_in_scope(member, key)
        ),
        runtime_revision=runtime_revision,
        physical_guard=partial(prepare_physical_guard, runtime),
        bind_device_operation=partial(bind_device_operation, runtime),
        accept_device_update=partial(accept_device_update, runtime),
        accept_device_stop=partial(receive_device_stop, runtime),
        read_device_record=partial(read_device_record, runtime),
        device_operation_io_scope=partial(device_operation_io_scope, runtime),
        parent_tool_source_extension_ids=runtime._components[parent].tool_source_extension_ids
        if parent
        else None,
        parent_sub_agent_source_extension_ids=runtime._components[
            parent
        ].sub_agent_source_extension_ids
        if parent
        else None,
        agent_loop=initialization.agent_loop,
        child_loop_source_extension_id=initialization.child_loop_source_extension_id,
        allowed_tool_names=initialization.allowed_tool_names,
        allowed_sub_agent_names=initialization.allowed_sub_agent_names,
        device_grants=initialization.device_grants,
        owning_root_run_id=root_id,
        parent_device_bridge=runtime._components[parent].runtime_device_bridge if parent else None,
    )


@contextmanager
def _terminal_read_scope(runtime: AgentRuntime, run_id: str, generation: int) -> Iterator[bool]:
    """Retain only the actual Runtime world provider, independently of Run execution."""
    ids = tuple(
        resource
        for item in runtime._resolved_extensions
        if item.registered.manifest.type == "world_state"
        for resource in runtime._extension_resources.resource_ids(
            runtime._runtime_resource_owner, item.registered.manifest.id
        )
    )
    use = runtime._control.resources.acquire_resources(ids)
    try:
        yield runtime._control.snapshot(run_id).generation == generation
    finally:
        released = runtime._control.resources.release_resources(use)
        notify_invocation_return(runtime, run_id, runtime_resource_released=released)


def _register_diagnostics(runtime: AgentRuntime, run_id: str) -> None:
    root_id = runtime._control.snapshot(run_id).root_run_id
    root = runtime._state_port.read_binding(root_id)
    runtime._diagnostics.register(
        run_id,
        root_run_id=root_id,
        scene_id=runtime.scene_scope.scene_id,
        scene_epoch=runtime.scene_scope.scene_epoch,
        external_run_id=root.external_run_id if root and root_id == run_id else None,
        external_root_run_id=root.external_run_id if root else None,
    )
    if root_id != run_id:
        binding = runtime._state_port.read_binding(run_id)
        if binding is not None and binding.external_run_id is not None:
            runtime._diagnostics.bind_external(run_id, binding.external_run_id)


def _validate_run_spec(spec: RunSpec) -> None:
    if not spec.goal.strip() or not spec.profile.strip():
        raise RuntimeContractError(
            "runtime.contract.invalid_payload", "Run goal and profile must be nonempty."
        )


def _idempotency_identity(spec: RunSpec) -> str:
    payload = to_json_dict(spec)
    del payload["idempotency_key"]
    return stable_json_hash(payload)


def _run_observation_sink(
    runtime: AgentRuntime, run_id: str, action_id: str | None, allowed_device_ids: frozenset[str]
) -> ObservationSink:
    return RuntimeObservationSink(
        delivery=runtime._observation_delivery,
        scene=runtime.scene_scope,
        runtime_instance_id=runtime.runtime_instance_id,
        bindings=tuple(
            item for item in runtime._observation_bindings if item.device_id in allowed_device_ids
        ),
        run_id=run_id,
        action_id=action_id,
        is_write_allowed=partial(is_run_authority_valid, runtime, run_id),
    )
