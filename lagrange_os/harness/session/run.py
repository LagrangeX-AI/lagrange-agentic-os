"""Northbound run contracts."""

from __future__ import annotations

from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Final, Literal, Mapping

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import freeze_json_mapping, to_json_value
from lagrange_os.harness.evaluation.contracts import OutcomeCriterion, validate_outcome_criteria

ExecutionMode = Literal["dry_run", "simulation", "real_run", "eval"]
RunStatus = Literal[
    "created",
    "running",
    "waiting",
    "recovering",
    "succeeded",
    "failed",
    "cancelled",
]
TERMINAL_RUN_STATUSES: Final[frozenset[RunStatus]] = frozenset({"succeeded", "failed", "cancelled"})


@dataclass(frozen=True)
class RunSpec:
    """Request to create one governed runtime run.

    ``goal`` is the human-readable objective for planning and observation.
    ``profile`` names a RuntimeProfile, which may be created in code or loaded
    from YAML before constructing the RuntimeProfileStore.
    ``inputs`` carries structured JSON-safe invocation data projected into
    ``AgentContext.inputs`` for the agent loop. It is not a runtime config,
    extension activation, or device selection channel. Runtime owns ``run_id``;
    client retry identity is expressed by ``idempotency_key``. Public root
    starts may carry ``external_run_id`` as an explicit provider-neutral
    association. It does not grant authority, identify a retry, or replace the
    local Run identity. Inputs are detached and deeply immutable at construction.
    Extension registration and activation are Runtime/Profile concerns, not
    per-run input.

    ``scene_id`` and ``scene_epoch`` are neutral raw intake metadata used to
    reject a Run routed to the wrong Runtime instance. A scene-bound root start
    must carry both and they must equal the Runtime's fixed scope. Child runs
    leave them unset: the Scene lives on the Runtime instance boundary and is
    inherited internally, so a child spec can never disagree with it. Like the
    external identities, these values are never copied into RunState or agent
    inputs. Harness does not interpret them beyond equality.
    """

    goal: str
    profile: str
    outcome_criteria: tuple[OutcomeCriterion, ...]
    inputs: Mapping[str, object] = field(default_factory=dict)
    idempotency_key: str | None = None
    external_run_id: str | None = None
    scene_id: str | None = None
    scene_epoch: int | None = None

    def __post_init__(self) -> None:
        validate_outcome_criteria(self.outcome_criteria)
        if not isinstance(self.inputs, MappingABC):
            raise TypeError("RunSpec.inputs must be a JSON-safe mapping.")
        object.__setattr__(self, "inputs", _freeze_inputs(self.inputs))
        if self.external_run_id is not None and not self.external_run_id.strip():
            raise ValueError("RunSpec.external_run_id must be non-empty when provided.")
        if self.idempotency_key is not None and (
            not isinstance(self.idempotency_key, str) or not self.idempotency_key.strip()
        ):
            raise ValueError("RunSpec.idempotency_key must be non-empty when provided.")
        if self.scene_id is not None and not self.scene_id.strip():
            raise ValueError("RunSpec.scene_id must be non-empty when provided.")
        if self.scene_epoch is not None and (
            not isinstance(self.scene_epoch, int)
            or isinstance(self.scene_epoch, bool)
            or self.scene_epoch <= 0
        ):
            raise ValueError("RunSpec.scene_epoch must be a positive integer when provided.")
        if (self.scene_id is None) != (self.scene_epoch is None):
            raise ValueError("RunSpec.scene_id and scene_epoch must be provided together.")


def _freeze_inputs(inputs: Mapping[str, object]) -> Mapping[str, object]:
    encoded = to_json_value(inputs)
    if not isinstance(encoded, dict):
        raise TypeError("RunSpec.inputs must be a JSON object.")
    return MappingProxyType({key: _freeze_input_value(value) for key, value in encoded.items()})


def _freeze_input_value(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_input_value(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_input_value(item) for item in value)
    if isinstance(value, float) and not isfinite(value):
        raise ValueError("RunSpec.inputs must contain finite JSON numbers.")
    return value


@dataclass(frozen=True)
class RunHandle:
    """Stable identity and creation metadata for one Runtime run."""

    run_id: str
    profile: str
    execution_mode: ExecutionMode
    created_at: str
    extension_snapshot_id: str


@dataclass(frozen=True)
class RunResult:
    """Serializable result projection for one run."""

    run_id: str
    status: RunStatus
    output: Mapping[str, object] = field(default_factory=dict)
    error: StructuredError | None = None
    completed_at: str | None = None
    evaluation_input: Mapping[str, object] | None = None
    terminal_world: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if self.terminal_world is not None:
            object.__setattr__(self, "terminal_world", freeze_json_mapping(self.terminal_world))
        if self.evaluation_input is not None:
            object.__setattr__(self, "evaluation_input", freeze_json_mapping(self.evaluation_input))
