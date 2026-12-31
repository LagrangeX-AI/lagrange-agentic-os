"""Scene admission for governed device dispatch."""

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.payloads import runtime_error
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.world_state import CapabilityView


def capability_view_for(
    context: AgentContext, device_id: str, capability: str
) -> CapabilityView | None:
    """Find a capability on the entity bound to the actual target Device."""
    if context.world_state is None:
        return None
    entity = context.run_device(device_id)
    if entity is None:
        return None
    return next((item for item in entity.capabilities if item.name == capability), None)


def capability_profile_error(
    context: AgentContext, device_id: str, capability: str
) -> StructuredError | None:
    """Reject a capability excluded from this Run's profile when facts exist."""
    view = capability_view_for(context, device_id, capability)
    device = context.run_device(device_id)
    profile = context.profile
    if context.execution_mode == "real_run" and device and device.authorized_profile:
        profile = device.authorized_profile
    if view is None or not view.supported_profiles or profile in view.supported_profiles:
        return None
    return StructuredError(
        code="policy.profile_denied",
        message=f"Capability does not support profile {profile}.",
        source="harness.kernel",
        details={
            "device_id": device_id,
            "capability": capability,
            "profile": profile,
            "supported_profiles": view.supported_profiles,
        },
    )


def device_approval_required(
    context: AgentContext,
    device_id: str,
    capability: str,
    *,
    has_human_task_provider: bool,
    skip_simulation_risk_approval: bool = False,
) -> bool:
    """Require approval for real execution or the actual Device's risk metadata.

    Simulation runs without a registered human_task provider skip this gate, so
    a simulation profile can reuse the real capability risk metadata. A
    registered provider keeps explicit approval and defaults to risk review.
    """
    if context.execution_mode == "simulation" and not has_human_task_provider:
        return False
    if (
        context.execution_mode == "real_run"
        and context.decision_constraints.require_real_device_approval
    ):
        return True
    view = capability_view_for(context, device_id, capability)
    if view is None:
        return False
    if context.execution_mode == "simulation" and skip_simulation_risk_approval is True:
        return view.requires_approval
    return view.risk_level in {"high", "critical"} or view.requires_approval


def device_entity_gating_error(
    *, context: AgentContext, device_id: str, capability: str
) -> StructuredError | None:
    """Require the decision's scene to bind and authorize the actual capability.

    This pure check does not grant dispatch permission; execution control,
    device grants and safety fences must still be checked at invocation.
    """
    if context.world_state is None:
        return runtime_error(
            "world_state.context.unavailable",
            "Device execution requires a trusted WorldState snapshot.",
        )
    entity = context.run_device(device_id)
    if entity is None:
        return StructuredError(
            code="world_state.mapping.missing_entity_binding",
            message="Device action is not bound to an entity in the current Run scope.",
            source="harness.kernel",
            details={
                "run_id": context.run_id,
                "device_id": device_id,
                "capability": capability,
            },
        )
    if capability_view_for(context, device_id, capability) is None:
        return StructuredError(
            code="world_state.mapping.unsupported_action",
            message="Device action capability is not allowed by the local Run device grant.",
            source="harness.kernel",
            details={
                "run_id": context.run_id,
                "device_id": device_id,
                "capability": capability,
            },
        )
    return None
