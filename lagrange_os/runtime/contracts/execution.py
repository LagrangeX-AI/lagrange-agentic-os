"""Runtime identity registration and execution-record plugin capabilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Protocol

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import assert_json_safe, freeze_json_mapping
from lagrange_os.common.time import normalize_iso
from lagrange_os.harness.devices.contracts import EntitySelector
from lagrange_os.harness.session.reporting import ExecutionRecordSink
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.contracts.scene import RuntimeServiceContext
from lagrange_os.runtime.storage.identity import StorageLocator

RegistrationStatus = Literal["confirmed", "pending", "rejected"]


@dataclass(frozen=True)
class RuntimeRegistration:
    """Register the original Runtime identity before any device can emit observations."""

    request_id: str
    context: RuntimeServiceContext
    source_sequence: int
    created_at: str
    storage_locator: StorageLocator = field(kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.storage_locator, StorageLocator):
            raise TypeError("Runtime registration requires its original storage locator.")
        scope = self.storage_locator.namespace
        if (scope.runtime_instance_id, scope.scene_id, scope.scene_epoch) != (
            self.context.runtime_instance_id,
            self.context.scene_scope.scene_id,
            self.context.scene_scope.scene_epoch,
        ):
            raise ValueError("Storage locator must address this original Runtime and Scene.")
        if self.source_sequence != 0:
            raise ValueError("Initial Runtime registration source_sequence must be zero.")
        object.__setattr__(
            self, "created_at", normalize_iso(self.created_at, "RuntimeRegistration.created_at")
        )
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("Runtime registration requires request_id.")
        if not isinstance(self.context, RuntimeServiceContext):
            raise TypeError("Runtime registration requires RuntimeServiceContext.")


@dataclass(frozen=True)
class RuntimeRegistrationResult:
    """Actual confirmation of the Runtime identity provided in the request."""

    request_id: str
    runtime_instance_id: str
    status: RegistrationStatus
    error: StructuredError | None = None

    def __post_init__(self) -> None:
        _validate_result(self.request_id, self.runtime_instance_id, self.status, self.error)


@dataclass(frozen=True)
class RootRunRegistration:
    """Minimal original root identity and task input; registration does not accept the Run."""

    request_id: str
    run_id: str
    goal: str
    inputs: Mapping[str, object]
    external_run_id: str | None = None

    def __post_init__(self) -> None:
        _validate_request(self.request_id, self.run_id, self.goal, self.inputs)
        object.__setattr__(self, "inputs", freeze_json_mapping(self.inputs))
        _external_identity(self.external_run_id)


@dataclass(frozen=True)
class RunRegistrationResult:
    """Root registration confirmation, pending responsibility or explicit rejection."""

    request_id: str
    run_id: str
    status: RegistrationStatus
    external_run_id: str | None = None
    error: StructuredError | None = None

    def __post_init__(self) -> None:
        _validate_result(self.request_id, self.run_id, self.status, self.error)
        _external_identity(self.external_run_id)


@dataclass(frozen=True)
class ChildRunRegistration:
    """Register one real OS child with its immutable direct-parent causality."""

    request_id: str
    run_id: str
    parent_run_id: str
    trigger_action_id: str
    goal: str
    inputs: Mapping[str, object]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_request(self.request_id, self.run_id, self.goal, self.inputs)
        object.__setattr__(self, "inputs", freeze_json_mapping(self.inputs))
        if (
            not isinstance(self.parent_run_id, str)
            or not self.parent_run_id.strip()
            or self.parent_run_id == self.run_id
        ):
            raise ValueError("Child registration requires a distinct direct parent.")
        if not isinstance(self.trigger_action_id, str) or not self.trigger_action_id.strip():
            raise ValueError("Child registration requires its original trigger action.")
        object.__setattr__(self, "metadata", freeze_json_mapping(self.metadata))


@dataclass(frozen=True)
class ChildRunRegistrationResult:
    """Echo the exact child, parent and trigger whose association was confirmed."""

    request_id: str
    run_id: str
    parent_run_id: str
    trigger_action_id: str
    status: RegistrationStatus
    external_run_id: str | None = None
    error: StructuredError | None = None

    def __post_init__(self) -> None:
        _validate_result(self.request_id, self.run_id, self.status, self.error)
        _external_identity(self.external_run_id)
        if (
            not isinstance(self.parent_run_id, str)
            or not self.parent_run_id.strip()
            or self.parent_run_id == self.run_id
        ):
            raise ValueError("Child registration result requires its distinct direct parent.")
        if not isinstance(self.trigger_action_id, str) or not self.trigger_action_id.strip():
            raise ValueError("Child registration result requires its trigger action.")


RegistrationOriginal = RuntimeRegistration | RootRunRegistration | ChildRunRegistration
RegistrationReceipt = RuntimeRegistrationResult | RunRegistrationResult | ChildRunRegistrationResult


def validate_registration_receipt(
    request: RegistrationOriginal, receipt: object
) -> RegistrationReceipt:
    """Match an original registration without granting a binding or execution rights."""
    if isinstance(request, RuntimeRegistration):
        if (
            type(receipt) is RuntimeRegistrationResult
            and receipt.request_id == request.request_id
            and receipt.runtime_instance_id == request.context.runtime_instance_id
        ):
            return receipt
    elif isinstance(request, RootRunRegistration):
        if (
            type(receipt) is RunRegistrationResult
            and (receipt.request_id, receipt.run_id) == (request.request_id, request.run_id)
            and (
                request.external_run_id is None
                or receipt.external_run_id == request.external_run_id
                or (receipt.status != "confirmed" and receipt.external_run_id is None)
            )
        ):
            return receipt
    elif (
        type(receipt) is ChildRunRegistrationResult
        and (receipt.request_id, receipt.run_id) == (request.request_id, request.run_id)
        and (receipt.parent_run_id, receipt.trigger_action_id)
        == (request.parent_run_id, request.trigger_action_id)
    ):
        return receipt
    raise RuntimeContractError(
        "runtime.registration.invalid_response",
        "Registration reply changed the original identity or lineage.",
    )


class RegistrationReceiptReader(Protocol):
    """Synchronize original registrations without granting execution authority."""

    def register_child_run(
        self, registration: ChildRunRegistration, *, timeout_s: float
    ) -> ChildRunRegistrationResult:
        """Deliver an existing child original and persist its external mapping on confirmation."""
        ...

    def read_registration_receipt(
        self, registration: RegistrationOriginal, *, timeout_s: float
    ) -> RegistrationReceipt | None:
        """Match original content and lineage to existing authoritative confirmation.

        None means no trustworthy confirmation is available. This call must not
        register identities, emit RPCs, publish execution facts or renew budgets.
        Root association alone does not confirm accepted or started lifecycle.
        """
        ...


class ExecutionRegistrationService(EntitySelector, Protocol):
    """Register original Runtime/Run identities without receiving the OS binding store."""

    def register_runtime(
        self, registration: RuntimeRegistration, *, timeout_s: float
    ) -> RuntimeRegistrationResult:
        """Confirm the original Runtime mapping before observations can be delivered."""
        ...

    def register_root_run(
        self, registration: RootRunRegistration, *, timeout_s: float
    ) -> RunRegistrationResult:
        """Confirm an external root association; this does not publish OS accepted."""
        ...

    def register_child_run(
        self, registration: ChildRunRegistration, *, timeout_s: float
    ) -> ChildRunRegistrationResult:
        """Confirm only the requested child and its original direct-parent/trigger relation."""
        ...


class ExecutionRecordsService(ExecutionRegistrationService, ExecutionRecordSink, Protocol):
    """Runtime-owned plugin split into registration and report-only consumer views."""


class RuntimeRegistrationPending(RuntimeContractError):
    """The original Runtime awaits external confirmation while remaining locally constructed."""

    def __init__(self, *, runtime_instance_id: str, request_id: str) -> None:
        super().__init__(
            "runtime.registration.pending", "Runtime registration confirmation is pending."
        )
        self.runtime_instance_id = runtime_instance_id
        self.request_id = request_id


class RunRegistrationPending(RuntimeContractError):
    """An original registration has no confirmation yet and must retain its identity."""

    def __init__(self, *, run_id: str, request_id: str, awaiting_delivery: bool = False) -> None:
        super().__init__(
            "runtime.registration.pending", "Run registration confirmation is pending."
        )
        self.run_id = run_id
        self.request_id = request_id
        self.awaiting_delivery = awaiting_delivery


def _validate_request(
    request_id: str, run_id: str, goal: str, inputs: Mapping[str, object]
) -> None:
    if not all(isinstance(value, str) and value.strip() for value in (request_id, run_id, goal)):
        raise ValueError("Registration identity and goal must be non-empty.")
    assert_json_safe(inputs)


def _validate_result(
    request_id: str, owner_id: str, status: RegistrationStatus, error: StructuredError | None
) -> None:
    if not all(isinstance(value, str) and value.strip() for value in (request_id, owner_id)):
        raise ValueError("Registration result identity must be non-empty.")
    if status not in {"confirmed", "pending", "rejected"}:
        raise ValueError("Registration result status is invalid.")
    if error is not None and not isinstance(error, StructuredError):
        raise TypeError("Registration error must be StructuredError.")
    if status == "confirmed" and error is not None:
        raise ValueError("Confirmed registration cannot include an error.")
    if status == "rejected" and error is None:
        raise ValueError("Rejected registration requires an explicit error.")


def _external_identity(value: str | None) -> None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError("External Run identity must be non-empty text when supplied.")
