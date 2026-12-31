"""Built-in extension composition rules."""

from __future__ import annotations

from lagrange_os.extensions.contracts import ExtensionComposition, ExtensionLifecycle, ExtensionType


def default_extension_composition_policy() -> dict[
    ExtensionType,
    ExtensionComposition,
]:
    """Return Runtime-owned composition mode for each extension type."""

    return {
        "storage": "singleton",
        "execution_records": "singleton",
        "world_state": "singleton",
        "agent_loop": "singleton",
        "hook": "extend",
        "tool": "extend",
        "sub_agent": "extend",
        "device_integration": "extend",
        "guardrail_policy": "chain",
        "human_task": "singleton",
        "evaluator": "extend",
    }


EXTENSION_CONSTRUCTION_ORDER: tuple[ExtensionType, ...] = (
    "storage",
    "execution_records",
    "world_state",
    "device_integration",
    "hook",
    "agent_loop",
    "tool",
    "sub_agent",
    "guardrail_policy",
    "human_task",
    "evaluator",
)


def extension_lifecycle(extension_type: ExtensionType) -> ExtensionLifecycle:
    """Return the OS-owned lifetime; profiles cannot override provider ownership."""
    if extension_type in {
        "storage",
        "execution_records",
        "hook",
        "world_state",
        "device_integration",
    }:
        return "runtime"
    return "run"
