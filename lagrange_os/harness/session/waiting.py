"""Persisted observations of admitted waiting, independent of mailbox authority."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast, get_args

from lagrange_os.common.serialization import freeze_json_mapping, from_json_dict
from lagrange_os.common.time import normalize_iso
from lagrange_os.harness.loop.payloads import WaitPayload
from lagrange_os.harness.loop.signals import WaitRequirement
from lagrange_os.harness.operations.contracts import OperationKind

WaitExitReason = Literal[
    "target_terminal",
    "target_unknown",
    "input_received",
    "non_wait",
    "scope_changed",
    "run_terminal",
]


@dataclass(frozen=True)
class RunWaitInterval:
    """Retain the first admitted WAIT and its observed interval, without execution rights.

    Empty target collections express unknown scope and never establish continuity
    from reason text alone. An exit records a local observation boundary, not a
    successful business result or physical stop. Original targets remain frozen.
    """

    __strict_json_fields__ = True

    wait_ref: str
    reason: str
    targets: Mapping[str, object]
    started_at: str
    ended_at: str | None = None
    exit_reason: WaitExitReason | None = None

    def __post_init__(self) -> None:
        for value in (self.wait_ref, self.reason):
            _identity(value)
        object.__setattr__(self, "started_at", normalize_iso(self.started_at, "wait.started_at"))
        if (self.ended_at is None) != (self.exit_reason is None):
            raise ValueError("A wait exit requires both its time and its basis.")
        if self.ended_at is not None:
            ended_at = normalize_iso(self.ended_at, "wait.ended_at")
            if ended_at < self.started_at or self.exit_reason not in get_args(WaitExitReason):
                raise ValueError("A wait exit must follow its admission with a known basis.")
            object.__setattr__(self, "ended_at", ended_at)
        validate_wait_targets(self.targets)
        object.__setattr__(self, "targets", freeze_json_mapping(self.targets))

    def validate_owner(self, run_id: str) -> None:
        """Reject operation targets outside the Run that retains or reports this interval."""
        operations = cast(tuple[Mapping[str, object], ...], self.targets["operation_refs"])
        if any(item["run_id"] != run_id for item in operations):
            raise ValueError("Wait operation identities must belong to the owning Run.")


def validate_wait_targets(targets: Mapping[str, object]) -> None:
    """Retain all operation identities and apply the original WaitPayload requirement bound."""
    if set(targets) != {"schema", "requirements", "operation_refs"}:
        raise ValueError("Wait targets require exactly schema, requirements and operation_refs.")
    if targets["schema"] != "os.wait-targets/v1":
        raise ValueError("Unsupported wait target schema.")
    requirements = targets["requirements"]
    operations = targets["operation_refs"]
    if not isinstance(requirements, (list, tuple)):
        raise ValueError("Wait requirements must be a sequence.")
    if not isinstance(operations, (list, tuple)):
        raise ValueError("Wait operation_refs must be a sequence.")
    parsed = []
    for requirement in requirements:
        if not isinstance(requirement, Mapping):
            raise TypeError("Wait requirements must be original structured references.")
        parsed.append(from_json_dict(requirement, WaitRequirement))
    WaitPayload(tuple(parsed))
    identities = []
    for operation in operations:
        if not isinstance(operation, Mapping):
            raise TypeError("Wait operation_refs must be structured references.")
        _validate_operation_target(operation)
        identities.append((operation["run_id"], operation["operation_id"]))
    if len(set(identities)) != len(identities):
        raise ValueError("Wait operation identities must be unique.")


def _validate_operation_target(operation: Mapping[str, object]) -> None:
    required = {"run_id", "operation_id", "kind", "operation_name", "target_id"}
    if not required.issubset(operation) or set(operation) - required - {
        "device_id",
        "dispatch_epoch",
    }:
        raise ValueError("Wait operations contain stable original identities only.")
    for name in required:
        _identity(operation[name])
    if operation["kind"] not in get_args(OperationKind):
        raise ValueError("Wait operation kind is invalid.")
    if ("device_id" in operation) != ("dispatch_epoch" in operation):
        raise ValueError("Wait device identity and dispatch epoch must be paired.")
    if "device_id" in operation:
        _identity(operation["device_id"])
        epoch = operation["dispatch_epoch"]
        if operation["kind"] != "device" or type(epoch) is not int or epoch < 1:
            raise ValueError("Wait device dispatch identity must belong to a device.")


def _identity(value: object) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError("Wait identities must be nonempty plain strings.")
