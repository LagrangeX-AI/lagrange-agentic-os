"""Protocol-neutral source facts attached to the original Operation record."""

import re
from dataclasses import dataclass, field
from typing import Literal

from lagrange_os.common.time import parse_iso


@dataclass(frozen=True)
class OperationSourceEvidence:
    """Immutable remote watermark and unmodified confirmation presence.

    Revisions are positive integers scoped to a binding and Operation identity.
    Digests are computed by the transport boundary before projection. Neither
    confirmation creates an outcome gate; missing and false remain distinct.
    Construction validates values without I/O and raises TypeError/ValueError.
    """

    binding_id: str
    revision: int
    digest: str
    remote_status: str
    stop_confirmed: bool | None = None
    terminal_confirmed: bool | None = None
    no_physical_effect: bool | None = None
    source_generation: str | None = None
    device_source_generation: str | None = None
    behavior_digest: str | None = None
    dispatch_state: str | None = None
    basis: str | None = None
    evidence_digest: str | None = None
    evidence_ref: str | None = None
    proof_digest: str | None = None
    result_present: bool | None = None
    progress_present: bool | None = None
    command_id: str | None = None
    native_task_ref: str | None = None
    observed_at: str | None = field(default=None, metadata={"omit_none": True})
    failure_origin: Literal["command", "task"] | None = field(
        default=None, metadata={"omit_none": True}
    )

    def __post_init__(self) -> None:
        if self.failure_origin is not None and not (
            self.failure_origin in {"command", "task"}
            and (self.failure_origin == "command" or self.native_task_ref)
            and self.remote_status in {"OPERATION_STATUS_FAILED", "OPERATION_STATUS_CANCELLED"}
            and self.terminal_confirmed is True
            and self.command_id
            and self.proof_digest
        ):
            raise ValueError(
                "Failure origin requires a confirmed command or original task failure."
            )
        if self.observed_at is not None:
            parse_iso(self.observed_at, "OperationSourceEvidence.observed_at")
        for name in ("binding_id", "digest", "remote_status"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"OperationSourceEvidence.{name} must be a string.")
            if not value.strip():
                raise ValueError(f"OperationSourceEvidence.{name} must be non-empty.")
        if self.remote_status.startswith("OPERATION_STATUS_") or any(
            item is not None
            for item in (
                self.source_generation,
                self.device_source_generation,
                self.behavior_digest,
                self.dispatch_state,
                self.basis,
                self.evidence_digest,
                self.evidence_ref,
                self.proof_digest,
                self.result_present,
                self.progress_present,
                self.command_id,
                self.native_task_ref,
            )
        ):
            if self.proof_digest is not None and (
                not self.evidence_ref or not re.fullmatch("[0-9a-f]{64}", self.proof_digest)
            ):
                raise ValueError("A dispatch proof must retain its reference and digest.")
            if not self.remote_status.startswith("OPERATION_STATUS_"):
                raise ValueError("Missing original device status.")
            if (self.basis == "local_read") != (self.dispatch_state is None):
                raise ValueError("Device read and dispatch origins are mutually exclusive.")
            if (self.basis == "aborted_before_send") != (
                self.dispatch_state == "ABORTED_BEFORE_SEND"
            ):
                raise ValueError("Unsent command basis and dispatch state disagree.")
            sent = self.dispatch_state in {"MAY_HAVE_SENT", "ACCEPTED", "REJECTED"}
            if sent != (self.command_id is not None):
                raise ValueError("Only sent device operations carry their original command ID.")
            if self.native_task_ref is not None and self.dispatch_state != "ACCEPTED":
                raise ValueError("Native task reference requires original peer acceptance.")
            for identity in (self.command_id, self.native_task_ref):
                if identity is not None and (not isinstance(identity, str) or not identity.strip()):
                    raise ValueError("Device command and native task references must be non-empty.")
            if not self.source_generation or not self.device_source_generation:
                raise ValueError("Device evidence requires lifecycle and device origins.")
            for digest in (self.digest, self.behavior_digest, self.evidence_digest):
                if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                    raise ValueError("Device evidence requires the original SHA-256 digests.")
            if type(self.result_present) is not bool or type(self.progress_present) is not bool:
                raise ValueError("Device result and progress must retain original presence.")
            if self.basis not in {
                "local_read",
                "aborted_before_send",
                "peer_rejected",
                "verified_no_physical_effect",
                "verified_stop",
                "terminal",
                "unresolved",
            }:
                raise ValueError("Unknown original evidence basis.")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int):
            raise TypeError("OperationSourceEvidence.revision must be an integer.")
        if self.revision <= 0:
            raise ValueError("OperationSourceEvidence.revision must be positive.")
        if self.no_physical_effect is True and self.terminal_confirmed is not True:
            raise ValueError("Passive evidence requires the original terminal receipt.")
        for value in (self.stop_confirmed, self.terminal_confirmed, self.no_physical_effect):
            if value is not None and not isinstance(value, bool):
                raise TypeError("Source confirmation must be bool or None.")


@dataclass(frozen=True)
class DeviceStopEvidence:
    """Native stop observation tied to one dispatched command and sealed device result."""

    binding_id: str
    final_revision: int
    stop_request_id: str
    source_generation: str
    stop_action_id: str
    native_task_id: str
    observed_at: str
    evidence_digest: str

    def __post_init__(self) -> None:
        for value in (
            self.binding_id,
            self.stop_request_id,
            self.source_generation,
            self.stop_action_id,
        ):
            if type(value) is not str or not value.strip():
                raise ValueError("Physical stop requires its original non-empty identities.")
        if type(self.final_revision) is not int or self.final_revision < 1:
            raise ValueError("Physical stop requires a positive final revision.")
        if not re.fullmatch(r"[0-9a-f]{64}", self.native_task_id):
            raise ValueError("Physical stop requires the opaque SHA-256 native task reference.")
        if not re.fullmatch(r"[0-9a-f]{64}", self.evidence_digest):
            raise ValueError("Physical stop requires its SHA-256 evidence digest.")
        parse_iso(self.observed_at, "DeviceStopEvidence.observed_at")


@dataclass(frozen=True)
class DeviceCloseEvidence:
    """One binding's authoritative lifecycle response for its original close request."""

    binding_id: str
    device_id: str
    source_generation: str
    close_request_id: str
    revision: int
    close_phase: str
    physical_stop_confirmed: bool | None
    control_revoked: bool | None
    no_side_effects: bool | None
    no_physical_effect: bool | None
    binding_released: bool | None
    pending_initialization: bool | None
    operation_count: int | None = None
    pending_count: int | None = None
    inventory_digest: str | None = None

    def __post_init__(self) -> None:
        for value in (
            self.binding_id,
            self.device_id,
            self.source_generation,
            self.close_request_id,
        ):
            if type(value) is not str or not value.strip():
                raise ValueError("Binding close requires nonempty immutable identities.")
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("Lifecycle revision must be positive.")
        if self.close_phase not in {"CLOSING", "CLOSED", "FAILED", "UNKNOWN"}:
            raise ValueError("Expected an original Close phase.")
        for flag in (
            self.physical_stop_confirmed,
            self.control_revoked,
            self.no_side_effects,
            self.no_physical_effect,
            self.binding_released,
            self.pending_initialization,
        ):
            if flag is not None and type(flag) is not bool:
                raise TypeError("Binding close confirmation fields must be boolean.")
        if any(
            item is not None
            for item in (self.operation_count, self.pending_count, self.inventory_digest)
        ) and (
            type(self.operation_count) is not int
            or type(self.pending_count) is not int
            or not 0 <= self.pending_count <= self.operation_count
            or not isinstance(self.inventory_digest, str)
            or not re.fullmatch("[0-9a-f]{64}", self.inventory_digest)
        ):
            raise ValueError("A frozen inventory requires both counts and its SHA-256 digest.")
        if self.no_side_effects and (not self.no_physical_effect or self.operation_count != 0):
            raise ValueError("No side effects requires an empty, motion-free inventory.")
        if self.binding_released or self.close_phase == "CLOSED" or self.no_physical_effect:
            if not (
                self.close_phase == "CLOSED"
                and self.binding_released is True
                and self.control_revoked is True
                and not (self.physical_stop_confirmed and self.no_physical_effect)
            ):
                raise ValueError("Incomplete or contradictory device close proof.")
