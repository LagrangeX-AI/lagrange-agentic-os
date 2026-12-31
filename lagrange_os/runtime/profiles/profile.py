"""Runtime profile contracts and helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Mapping, get_args

from lagrange_os.extensions.contracts import ExtensionType
from lagrange_os.extensions.hooks import HookCapabilities
from lagrange_os.harness.session.run import ExecutionMode
from lagrange_os.harness.session.run_controls import RunControls, RunDecisionControls

_EXTENSION_TYPES = set(get_args(ExtensionType))


@dataclass(frozen=True)
class ConcurrentDecisionPolicy:
    """Runtime policy controlling AgentDecision group admission and dispatch."""

    enabled: bool = False
    max_decisions_per_step: int = 1
    max_parallel_dispatches: int = 1
    allowed_kinds: tuple[str, ...] = (
        "tool_call",
        "device_action",
        "select_entity",
    )

    def __post_init__(self) -> None:
        if self.max_decisions_per_step <= 0:
            raise ValueError("ConcurrentDecisionPolicy.max_decisions_per_step must be positive.")
        if self.max_parallel_dispatches <= 0:
            raise ValueError("ConcurrentDecisionPolicy.max_parallel_dispatches must be positive.")
        object.__setattr__(self, "allowed_kinds", tuple(self.allowed_kinds))
        for kind in self.allowed_kinds:
            if not isinstance(kind, str) or not kind.strip():
                raise ValueError(
                    "ConcurrentDecisionPolicy.allowed_kinds must be non-empty strings."
                )


@dataclass(frozen=True)
class RuntimeProfile:
    """Immutable App-supplied execution controls and selected provider identities."""

    name: str
    max_inflight_operations_per_run: int = field(kw_only=True)
    execution_mode: ExecutionMode = "dry_run"
    active_extension_ids: Mapping[ExtensionType, tuple[str, ...]] = field(default_factory=dict)
    max_child_run_depth: int = 1
    require_real_device_approval: bool = True
    concurrent_decision_policy: ConcurrentDecisionPolicy = field(
        default_factory=ConcurrentDecisionPolicy
    )
    recovery_timeout_s: float = 60.0
    cleanup_grace_timeout_s: float = 5.0
    soft_anomaly_codes: tuple[str, ...] = ()
    max_duration_s: float = 300.0
    call_timeout_s: float = 30.0
    planner_call_timeout_s: float | None = field(
        default=None, kw_only=True, metadata={"omit_none": True}
    )
    max_control_calls: int = 64
    max_wake_after_s: float = 300.0
    max_iterations: int = 32
    default_child_timeout_s: float = 300.0
    evaluator_timeout_s: float = 30.0
    reserved_query_slots: int = 0
    allow_hook_budget_freeze: bool | None = None
    max_hook_freeze_s: float = 1800.0
    hook_capabilities: Mapping[str, HookCapabilities] = field(default_factory=dict)
    recent_history_limit: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.soft_anomaly_codes, tuple) or any(
            not isinstance(code, str) or not code.strip() for code in self.soft_anomaly_codes
        ):
            raise ValueError("RuntimeProfile.soft_anomaly_codes must be a tuple of nonempty codes.")
        self._validate_hook_capabilities()
        RunControls(
            reserved_query_slots=self.reserved_query_slots,
            recent_history_limit=self.recent_history_limit,
            max_inflight_operations_per_run=self.max_inflight_operations_per_run,
            max_duration_s=self.max_duration_s,
            call_timeout_s=self.call_timeout_s,
            planner_call_timeout_s=self.planner_call_timeout_s,
            max_control_calls=self.max_control_calls,
            max_wake_after_s=self.max_wake_after_s,
            recovery_timeout_s=self.recovery_timeout_s,
            cleanup_grace_timeout_s=self.cleanup_grace_timeout_s,
        )
        if not self.name.strip():
            raise ValueError("RuntimeProfile.name must be non-empty.")
        if self.execution_mode not in ("dry_run", "simulation", "real_run", "eval"):
            raise ValueError(f"Unsupported RuntimeProfile.execution_mode: {self.execution_mode}")
        if self.execution_mode == "real_run":
            if not self.require_real_device_approval:
                raise ValueError("real_run profiles must require real device approval.")
            if self.active_extension_ids.get(
                "device_integration"
            ) and not self.active_extension_ids.get("human_task"):
                raise ValueError("real_run device integrations require a human_task provider.")
        if self.max_child_run_depth < 0:
            raise ValueError("RuntimeProfile.max_child_run_depth must be non-negative.")
        if (
            type(self.max_inflight_operations_per_run) is not int
            or self.max_inflight_operations_per_run <= 0
        ):
            raise ValueError(
                "RuntimeProfile.max_inflight_operations_per_run must be a positive integer."
            )
        if self.max_iterations <= 0:
            raise ValueError("RuntimeProfile.max_iterations must be positive.")
        if not isfinite(self.evaluator_timeout_s) or self.evaluator_timeout_s <= 0:
            raise ValueError("RuntimeProfile.evaluator_timeout_s must be finite and positive.")
        if self.default_child_timeout_s <= 0:
            raise ValueError("RuntimeProfile.default_child_timeout_s must be positive.")
        object.__setattr__(
            self,
            "active_extension_ids",
            MappingProxyType(
                _normalize_extension_ids(self.active_extension_ids, "active_extension_ids")
            ),
        )

    def _validate_hook_capabilities(self) -> None:
        if self.allow_hook_budget_freeze is None:
            object.__setattr__(self, "allow_hook_budget_freeze", self.execution_mode != "real_run")
        elif type(self.allow_hook_budget_freeze) is not bool:
            raise ValueError("allow_hook_budget_freeze must be a boolean.")
        if not isfinite(self.max_hook_freeze_s) or self.max_hook_freeze_s <= 0:
            raise ValueError("max_hook_freeze_s must be finite and positive.")
        for hook_id, capabilities in self.hook_capabilities.items():
            if hook_id not in self.active_extension_ids.get("hook", ()) or not isinstance(
                capabilities, HookCapabilities
            ):
                raise ValueError("Capabilities must belong to a selected hook.")
        object.__setattr__(
            self, "hook_capabilities", MappingProxyType(dict(self.hook_capabilities))
        )

    def run_controls(self) -> RunControls:
        """Project fixed execution controls without exposing Runtime configuration to Harness."""
        policy = self.concurrent_decision_policy
        return RunControls(
            reserved_query_slots=self.reserved_query_slots,
            recent_history_limit=self.recent_history_limit,
            require_real_device_approval=self.require_real_device_approval,
            decision=RunDecisionControls(
                concurrency_enabled=policy.enabled,
                max_decisions_per_step=policy.max_decisions_per_step,
                max_parallel_dispatches=policy.max_parallel_dispatches,
                allowed_kinds=policy.allowed_kinds,
            ),
            recovery_timeout_s=self.recovery_timeout_s,
            cleanup_grace_timeout_s=self.cleanup_grace_timeout_s,
            max_duration_s=self.max_duration_s,
            call_timeout_s=self.call_timeout_s,
            planner_call_timeout_s=self.planner_call_timeout_s,
            max_control_calls=self.max_control_calls,
            max_wake_after_s=self.max_wake_after_s,
            max_iterations=self.max_iterations,
            max_inflight_operations_per_run=self.max_inflight_operations_per_run,
        )


def _normalize_extension_ids(
    value: Mapping[ExtensionType, tuple[str, ...]],
    field_name: str,
) -> dict[ExtensionType, tuple[str, ...]]:
    normalized: dict[ExtensionType, tuple[str, ...]] = {}
    for extension_type, ids in value.items():
        if extension_type not in _EXTENSION_TYPES:
            raise ValueError(f"Unsupported RuntimeProfile.{field_name} key: {extension_type}")
        if not isinstance(ids, tuple | list):
            raise TypeError(f"RuntimeProfile.{field_name}[{extension_type}] must be a sequence.")
        normalized[extension_type] = tuple(_non_empty_string(item, field_name) for item in ids)
    return normalized


def _non_empty_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"RuntimeProfile.{field_name} values must be non-empty strings.")
    return value
