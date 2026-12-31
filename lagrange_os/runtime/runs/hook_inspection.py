"""Build full checkpoint inspection details from the original immutable governed candidate."""

from collections.abc import Mapping

from lagrange_os.common.serialization import freeze_json_mapping
from lagrange_os.extensions.hooks import HookAction, HookRequest
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.loop.decision import AgentDecision


def _action_detail(action: HookAction, decision: AgentDecision) -> dict[str, object]:
    """Project one governed AgentDecision with its concrete operation and arguments."""
    event = decision.to_event_payload()
    payload = event.pop("payload")
    assert isinstance(payload, dict)
    entry = {key: value for key, value in event.items() if value is not None}
    entry.update({key: value for key, value in payload.items() if value is not None})
    if action.target_id is not None:
        entry["target_id"] = action.target_id
    return entry


def inspection_summary(
    request: HookRequest, context: AgentContext, decisions: tuple[AgentDecision, ...]
) -> Mapping[str, object]:
    """Return full context metadata, world counts, and concrete governed action details."""
    world = context.world_state
    return freeze_json_mapping(
        {
            "stage": request.stage,
            "context": {
                "profile": context.profile,
                "execution_mode": context.execution_mode,
                "remaining_duration_s": context.remaining_duration_s,
            },
            "world": {
                "read_status": context.world_state_quality.status,
                "available_device_count": len(context.available_devices),
                "observed_device_state_count": sum(
                    len(device.device_states) for device in world.devices
                )
                if world is not None
                else None,
                "scene_device_count": len(world.devices) if world is not None else None,
            },
            "actions": [
                _action_detail(action, decision)
                for action, decision in zip(request.actions, decisions, strict=True)
            ],
            "error_codes": request.error_codes,
        }
    )
