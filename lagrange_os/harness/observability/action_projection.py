"""Pure Action context projection from the original input and committed group facts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from lagrange_os.harness.loop.payloads import DeviceActionPayload
from lagrange_os.harness.observability import execution_reporting as projection
from lagrange_os.harness.session.decision_groups import DecisionGroup


@dataclass(frozen=True)
class ActionProjectionContext:
    """Fixed iteration and device identities captured from the original planning input."""

    iteration_id: str
    device_ids_by_device: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "device_ids_by_device", MappingProxyType(dict(self.device_ids_by_device))
        )


def action_context_key(
    group: DecisionGroup, index: int, context: ActionProjectionContext
) -> projection.ActionContextKey:
    """Resolve attribution from the admitted group and its original planning input."""
    decision = group.effective_decisions[index]
    result = next((item for item in group.results if item.decision_index == index), None)
    bound = group.action_device_ids[index] if group.action_device_ids else None
    device_id: object = bound
    if bound is None and decision.kind == "select_entity" and result is not None:
        device_id = result.result.get("device_id")
        if not isinstance(device_id, str) or not device_id:
            device_id = result.operation.target_description if result.operation else None
    elif bound is None:
        device_id = None
        if (
            result is not None
            and result.operation is not None
            and result.operation.kind == "device"
        ):
            device_id = result.operation.target_id
        elif decision.kind == "device_action":
            device_id = decision.require_payload(DeviceActionPayload).device_id
        device_id = (
            context.device_ids_by_device.get(device_id) if isinstance(device_id, str) else None
        )
    if not isinstance(device_id, str) or not device_id:
        device_id = None
    return group.iteration_id or context.iteration_id, device_id
