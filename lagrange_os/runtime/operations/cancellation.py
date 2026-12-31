"""Nonblocking Stop requests against original Control-owned invocation handles."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from lagrange_os.harness.session.state_port import RunEvidencePending, RunRevisionConflict
from lagrange_os.harness.tools.interfaces import ToolProvider
from lagrange_os.runtime.control import InvocationReference
from lagrange_os.runtime.operations.invocations import InvocationOwner

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


@dataclass(frozen=True)
class StopRequestReceipt:
    """Control request receipt, distinct from any Run terminal or physical stop fact."""

    call_ids: tuple[str, ...]
    control_ids: tuple[str, ...]
    pending_call_ids: tuple[str, ...]


def request_stop(
    runtime: AgentRuntime,
    run_id: str | None,
    *,
    reason: str | None,
    recovery_generation: int | None = None,
) -> StopRequestReceipt:
    """Seal original calls, then notify independent finite Stop workers.

    A Recovery sweep or its original Stop continuation supplies its own generation.
    Recovery continues only original calls already sealed by containment, plus
    obsolete verification authority. The whole-root gate is not a Stop target.
    It cannot revoke a still-current unsealed Recovery verification, including one
    admitted by a newer generation. Already-sealed calls and ending scopes retain
    their Stop duty; ordinary Cancel/Close supplies no Recovery exemption.
    """
    calls = tuple(
        item
        for item in runtime._control.calls.invocations()
        if (run_id is None or runtime._control.is_in_scope(item.ticket.run_id, run_id))
        and (recovery_generation is None or item.sealed or item.request.kind == "verification")
    )
    pending = []
    ids = []
    for pending_original in calls:
        original = runtime._control.calls.seal_invocation(
            pending_original.ticket, recovery_generation=recovery_generation
        )
        if original is None:
            continue
        owner = original.request.control_handle
        if not original.dispatched and isinstance(owner, InvocationOwner) and owner.is_approval:
            # Sealing prevents dispatch. The Run writer owns the registration and settlement.
            continue
        control_id = stop_control_id(original)
        ids.append(control_id)
        if original.dispatched and runtime._control.calls.stop_claimed(control_id):
            continue
        try:
            runtime._work.submit_call(
                "stop",
                control_id,
                partial(_stop_original, runtime, original, control_id, reason),
                run_id=original.ticket.run_id,
            )
        except (BufferError, RuntimeError):
            # The original sealed invocation still owns resources and its unmet Stop duty.
            pending.append(original.ticket.call_id)
    return StopRequestReceipt(
        tuple(item.ticket.call_id for item in calls), tuple(ids), tuple(pending)
    )


def _stop_original(
    runtime: AgentRuntime, original: InvocationReference, control_id: str, reason: str | None
) -> None:
    from lagrange_os.runtime.operations.controls import call_original_control
    from lagrange_os.runtime.operations.invocations import (
        notify_invocation_return,
        retire_undispatched,
    )

    if not original.dispatched:
        try:
            retire_undispatched(runtime, original.ticket)
        except (RunEvidencePending, RunRevisionConflict):
            # The sealed invocation and its retained acceptance own confirmation;
            # this finite Stop worker has no remaining physical call to perform.
            notify_invocation_return(runtime, original.ticket.run_id)
        return
    call_original_control(
        runtime,
        original.ticket.call_id,
        control_id,
        kind="stop",
        reason=reason,
        phase_by_return=stop_phase_depends_on_return(original),
    )


def stop_control_id(original: InvocationReference) -> str:
    """Queue Stop work against the observed call or Operation phase."""
    return original.stop_control_id(phase_by_return=stop_phase_depends_on_return(original))


def stop_phase_depends_on_return(original: InvocationReference) -> bool:
    """Choose phase-aware cancellation for Tool calls and Human verification submissions."""
    if original.request.kind == "verification":
        return True
    owner = original.request.control_handle
    return isinstance(owner, InvocationOwner) and isinstance(owner.provider, ToolProvider)
