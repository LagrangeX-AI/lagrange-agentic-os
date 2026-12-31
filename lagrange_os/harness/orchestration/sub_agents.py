"""Sub-agent contracts and provider interfaces."""

from __future__ import annotations

from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Mapping, Protocol, cast, runtime_checkable

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import assert_json_safe
from lagrange_os.extensions.interfaces import ExtensionResourceRegistrar
from lagrange_os.harness.devices.contracts import DeviceCapabilityGrant
from lagrange_os.harness.evaluation.contracts import OutcomeCriterion
from lagrange_os.harness.extensions.interfaces import ProposalFeedbackReader
from lagrange_os.harness.session.run import RunSpec

if TYPE_CHECKING:
    from lagrange_os.harness.loop.interfaces import AgentLoop


@dataclass(frozen=True, slots=True)
class DeviceRequirement:
    """Declare one unbound device group required by a SubAgent."""

    device_type: str
    count: int = 1
    capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.device_type, str) or not self.device_type.strip():
            raise ValueError("DeviceRequirement.device_type must be non-empty.")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count <= 0:
            raise ValueError("DeviceRequirement.count must be a positive integer.")
        if not all(
            isinstance(capability, str) and capability.strip() for capability in self.capabilities
        ):
            raise ValueError("DeviceRequirement.capabilities must contain non-empty strings.")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("DeviceRequirement.capabilities must contain unique values.")


@dataclass(frozen=True)
class SubAgentSpec:
    """Serializable child-run capability exposed through AgentContext."""

    name: str
    description: str
    version: str
    input_schema: Mapping[str, object]
    allowed_tools: tuple[str, ...] = ()
    allowed_sub_agents: tuple[str, ...] = ()
    required_devices: tuple[DeviceRequirement, ...] = ()
    max_iterations: int | None = None
    execution_role: Literal["workflow", "business_diagnostics"] = "workflow"

    def __post_init__(self) -> None:
        if self.execution_role not in {"workflow", "business_diagnostics"}:
            raise ValueError("Unsupported SubAgentSpec.execution_role.")
        if self.execution_role == "business_diagnostics" and self.required_devices:
            raise ValueError("Business diagnostics cannot require devices.")
        if not self.name.strip():
            raise ValueError("SubAgentSpec.name must be non-empty.")
        if not self.version.strip():
            raise ValueError("SubAgentSpec.version must be non-empty.")
        for field_name, values in (
            ("allowed_tools", self.allowed_tools),
            ("allowed_sub_agents", self.allowed_sub_agents),
        ):
            if not all(isinstance(value, str) and value.strip() for value in values):
                raise ValueError(f"SubAgentSpec.{field_name} must contain non-empty strings.")
            if len(set(values)) != len(values):
                raise ValueError(f"SubAgentSpec.{field_name} must contain unique values.")
        if not all(
            isinstance(requirement, DeviceRequirement) for requirement in self.required_devices
        ):
            raise TypeError("SubAgentSpec.required_devices must contain DeviceRequirement values.")
        device_types = tuple(requirement.device_type for requirement in self.required_devices)
        if len(set(device_types)) != len(device_types):
            raise ValueError(
                "SubAgentSpec.required_devices must contain unique device_type values."
            )
        if self.max_iterations is not None and self.max_iterations <= 0:
            raise ValueError("SubAgentSpec.max_iterations must be positive.")
        assert_json_safe(self.input_schema)


@dataclass(frozen=True)
class DelegateRequest:
    """Request to start one asynchronous sub-agent delegation."""

    parent_run_id: str
    child_run_id: str
    trigger_action_id: str
    sub_agent: str
    goal: str
    inputs: Mapping[str, object]
    timeout_s: float | None = None
    grants: tuple[DeviceCapabilityGrant, ...] = ()

    def __post_init__(self) -> None:
        if not self.parent_run_id.strip():
            raise ValueError("DelegateRequest.parent_run_id must be non-empty.")
        if not self.child_run_id.strip():
            raise ValueError("DelegateRequest.child_run_id must be non-empty.")
        if not self.trigger_action_id.strip():
            raise ValueError("DelegateRequest.trigger_action_id must be non-empty.")
        if not self.sub_agent.strip():
            raise ValueError("DelegateRequest.sub_agent must be non-empty.")
        if not self.goal.strip():
            raise ValueError("DelegateRequest.goal must be non-empty.")
        if self.timeout_s is not None and self.timeout_s <= 0:
            raise ValueError("DelegateRequest.timeout_s must be positive.")
        device_ids = tuple(grant.device_id for grant in self.grants)
        if len(set(device_ids)) != len(device_ids):
            raise ValueError("DelegateRequest.grants must contain unique device IDs.")
        assert_json_safe(self.inputs)


class DelegationNotStarted(Exception):
    """The child owner proved this original request created no child responsibility.

    Registration, construction or commit uncertainty must use its original pending
    path instead. A generic exception does not provide this no-effect proof.
    """

    def __init__(self, child_run_id: str, error: StructuredError) -> None:
        super().__init__(error.message)
        self.child_run_id = child_run_id
        self.error = error


@dataclass(frozen=True)
class SubAgentRuntimeDeps:
    """Runtime-only capabilities injected while constructing one child loop.

    Resource ownership and identity belong to the reserved child, not its
    parent. Borrowed parent or external clients must not be registered for child close.
    """

    resources: ExtensionResourceRegistrar | None = None
    run_id: str | None = None
    proposal_feedback: ProposalFeedbackReader | None = None


@runtime_checkable
class SubAgentProvider(Protocol):
    """Provider for workflow-style child runs."""

    spec: SubAgentSpec

    def create_outcome_criteria(self, request: DelegateRequest) -> tuple[OutcomeCriterion, ...]:
        """Derive trusted child standards from validated inputs, never inherit parent goals.

        This provider policy owns thresholds and required conditions. Agent
        request fields may select task parameters but cannot replace this policy.
        """
        ...

    def create_agent_loop(
        self,
        spec: RunSpec,
        deps: SubAgentRuntimeDeps,
    ) -> AgentLoop: ...


@runtime_checkable
class SubAgentRegistry(Protocol):
    """Registry visible to the Harness kernel."""

    def list(self) -> tuple[SubAgentProvider, ...]: ...


def sub_agent_spec(provider: object) -> SubAgentSpec | None:
    """Return the static SubAgentSpec exposed by a provider, if valid."""

    spec = getattr(provider, "spec", None)
    return spec if isinstance(spec, SubAgentSpec) else None


def sub_agent_specs(providers: tuple[object, ...]) -> tuple[SubAgentSpec, ...]:
    """Return serializable specs that may be projected into AgentContext."""

    specs: list[SubAgentSpec] = []
    for provider in providers:
        spec = sub_agent_spec(provider)
        if spec is not None:
            specs.append(spec)
    return tuple(specs)


def find_sub_agent_provider(
    providers: tuple[object, ...],
    name: str,
) -> SubAgentProvider | None:
    """Return the provider whose static spec matches ``name``."""

    for provider in providers:
        spec = sub_agent_spec(provider)
        if spec is not None and spec.name == name:
            return cast(SubAgentProvider, provider)
    return None


def validate_sub_agent_inputs(
    inputs: Mapping[str, object],
    schema: Mapping[str, object],
) -> str | None:
    """Return the first mismatch against the supported object-schema subset."""

    if not schema:
        return None
    if schema.get("type") not in (None, "object"):
        return "input_schema.type must be 'object'"
    required = schema.get("required", ())
    if not isinstance(required, list | tuple) or not all(
        isinstance(name, str) and name for name in required
    ):
        return "input_schema.required must contain non-empty strings"
    for name in required:
        if name not in inputs:
            return f"inputs.{name} is required"

    properties = schema.get("properties", {})
    if not isinstance(properties, MappingABC):
        return "input_schema.properties must be an object"
    if schema.get("additionalProperties") is False:
        unexpected = sorted(set(inputs) - set(properties))
        if unexpected:
            return f"inputs.{unexpected[0]} is not allowed"
    for name, value in inputs.items():
        property_schema = properties.get(name)
        if not isinstance(property_schema, MappingABC):
            continue
        expected_type = property_schema.get("type")
        if expected_type is not None and not _matches_json_type(value, expected_type):
            return f"inputs.{name} must be {expected_type}"
    return None


def _matches_json_type(value: object, expected_type: object) -> bool:
    expected_types = (
        tuple(expected_type) if isinstance(expected_type, list | tuple) else (expected_type,)
    )
    return any(
        (kind == "object" and isinstance(value, MappingABC))
        or (kind == "array" and isinstance(value, list | tuple))
        or (kind == "string" and isinstance(value, str))
        or (kind == "integer" and isinstance(value, int) and not isinstance(value, bool))
        or (kind == "number" and isinstance(value, int | float) and not isinstance(value, bool))
        or (kind == "boolean" and isinstance(value, bool))
        or (kind == "null" and value is None)
        for kind in expected_types
    )
