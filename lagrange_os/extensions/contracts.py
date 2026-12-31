"""Extension registration and activation contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, get_args

from lagrange_os.common.serialization import freeze_json_mapping
from lagrange_os.extensions.hooks import HookCapabilities

ExtensionType = Literal[
    "hook",
    "storage",
    "agent_loop",
    "sub_agent",
    "tool",
    "guardrail_policy",
    "human_task",
    "device_integration",
    "world_state",
    "execution_records",
    "evaluator",
]

_EXTENSION_TYPES = frozenset(get_args(ExtensionType))

ExtensionComposition = Literal["singleton", "extend", "chain"]
ExtensionLifecycle = Literal["runtime", "run"]
ExtensionConstructionStatus = Literal["not_created", "created", "failed"]
ExtensionRuntimeCapability = Literal["proposal_feedback"]

_EXTENSION_RUNTIME_CAPABILITIES = frozenset(get_args(ExtensionRuntimeCapability))


@dataclass(frozen=True)
class ExtensionManifest:
    """Catalog fact source for one extension provider.

    `factory_ref` is an audit/debug reference recorded in `ExtensionSnapshot`;
    Runtime never imports code from it dynamically. Provider shape is validated
    by the registry and composition root according to `type`.
    """

    id: str
    type: ExtensionType
    version: str
    display_name: str
    description: str
    factory_ref: str
    supported_profiles: tuple[str, ...] = ()
    default_config: Mapping[str, object] = field(default_factory=dict)
    required_runtime_capabilities: tuple[ExtensionRuntimeCapability, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty(self.id, "ExtensionManifest.id")
        if self.type not in _EXTENSION_TYPES:
            raise ValueError(f"Unsupported ExtensionManifest.type: {self.type}")
        _require_non_empty(self.version, "ExtensionManifest.version")
        _require_non_empty(self.display_name, "ExtensionManifest.display_name")
        _require_non_empty(self.description, "ExtensionManifest.description")
        _require_non_empty(self.factory_ref, "ExtensionManifest.factory_ref")
        if len(set(self.required_runtime_capabilities)) != len(self.required_runtime_capabilities):
            raise ValueError("ExtensionManifest.required_runtime_capabilities must be unique.")
        for capability in self.required_runtime_capabilities:
            if capability not in _EXTENSION_RUNTIME_CAPABILITIES:
                raise ValueError(f"Unsupported runtime capability: {capability}")
            if self.type not in {"agent_loop", "sub_agent"}:
                raise ValueError(f"Runtime capability {capability} is not allowed for {self.type}.")
        object.__setattr__(self, "default_config", freeze_json_mapping(self.default_config))
        object.__setattr__(self, "supported_profiles", tuple(self.supported_profiles))
        object.__setattr__(
            self, "required_runtime_capabilities", tuple(self.required_runtime_capabilities)
        )


@dataclass(frozen=True)
class ExtensionActivationConfig:
    """Profile-owned activation config before Runtime composition."""

    type: ExtensionType
    id: str


@dataclass(frozen=True)
class ExtensionSnapshotEntry:
    """Serializable provider configuration and actual construction outcome."""

    id: str
    type: ExtensionType
    version: str
    composition: ExtensionComposition
    config_hash: str
    provider_ref: str
    status: ExtensionConstructionStatus = "not_created"
    required_runtime_capabilities: tuple[ExtensionRuntimeCapability, ...] = ()

    hook_capabilities: HookCapabilities | None = None


@dataclass(frozen=True)
class ExtensionSnapshot:
    """Audit snapshot of active extensions for one run."""

    snapshot_id: str
    run_id: str
    profile: str
    execution_mode: str
    entries: tuple[ExtensionSnapshotEntry, ...]
    created_at: str
    runtime_snapshot_id: str


@dataclass(frozen=True)
class RuntimeExtensionSnapshot:
    """Actual Runtime provider construction facts, including failed attempts."""

    snapshot_id: str
    runtime_instance_id: str
    profile: str
    entries: tuple[ExtensionSnapshotEntry, ...]
    created_at: str

    allow_hook_budget_freeze: bool = False
    max_hook_freeze_s: float = 1800.0


@dataclass(frozen=True)
class ExtensionBundle:
    """Delivery unit for default, app, ops, platform, or device providers.

    Providers stay typed as `object` at this contract boundary so this module
    remains pure data. Runtime registry validates the required provider shape.
    """

    name: str
    version: str
    providers: tuple[object, ...]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty(self.name, "ExtensionBundle.name")
        _require_non_empty(self.version, "ExtensionBundle.version")
        object.__setattr__(self, "providers", tuple(self.providers))
        object.__setattr__(self, "metadata", freeze_json_mapping(self.metadata))


def _require_non_empty(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")
