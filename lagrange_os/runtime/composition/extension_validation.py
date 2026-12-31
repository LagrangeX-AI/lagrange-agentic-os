"""Validate constructed provider instances before exposing them to a Run."""

from lagrange_os.extensions.contracts import ExtensionType
from lagrange_os.harness.orchestration.sub_agents import SubAgentSpec
from lagrange_os.harness.tools.contracts import ToolSpec
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.external_calls import external_call

_REQUIRED_EXTENSION_METHODS: dict[ExtensionType, tuple[str, ...]] = {
    "agent_loop": ("next",),
    "evaluator": ("evaluate", "validate_criterion"),
    "tool": ("invoke_tool", "get_operation", "cancel_operation"),
    "sub_agent": ("create_agent_loop", "create_outcome_criteria"),
    "guardrail_policy": ("review",),
    "human_task": (
        "submit_task",
        "get_operation",
        "cancel_operation",
    ),
}

_REQUIRED_EXTENSION_ATTR_TYPES: dict[ExtensionType, dict[str, type[object]]] = {
    "tool": {"spec": ToolSpec},
    "sub_agent": {"spec": SubAgentSpec},
}


def validate_created_extension(extension_type: ExtensionType, created: object) -> None:
    """Reject provider instances that do not implement their declared extension contract."""
    for method in _REQUIRED_EXTENSION_METHODS.get(extension_type, ()):
        with external_call("runtime.extension.provider_create_failed"):
            value = getattr(created, method, None)
        if not callable(value):
            raise RuntimeContractError(
                "runtime.extension.invalid_instance",
                f"{extension_type} provider returned object without {method}().",
            )
    for attr, expected_type in _REQUIRED_EXTENSION_ATTR_TYPES.get(extension_type, {}).items():
        with external_call("runtime.extension.provider_create_failed"):
            value = getattr(created, attr, None)
        if not isinstance(value, expected_type):
            raise RuntimeContractError(
                "runtime.extension.invalid_instance",
                f"{extension_type} provider returned object without "
                f"{expected_type.__name__} {attr}.",
            )
