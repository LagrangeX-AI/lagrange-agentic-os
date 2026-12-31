"""Recoverable operation lifecycle contracts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Literal, Mapping

from common_sdk_values.operation import validate_operation_facts

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.evidence_limits import (
    MAX_EXECUTION_OUTPUT_BYTES,
    EvidenceLimitError,
    evidence_size,
)
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.operation_evidence import (
    DeviceCloseEvidence,
    DeviceStopEvidence,
    OperationSourceEvidence,
)
from lagrange_os.common.serialization import to_json_dict, to_json_value
from lagrange_os.harness.devices.contracts import DeviceFailureResponse
from lagrange_os.harness.operations.effect_verification import (
    AppDeviceEffectInference,
    DeviceEffectVerification,
)

OperationKind = Literal["tool", "device", "delegation", "approval", "human_task"]
OperationOutcome = Literal["none", "complete", "partial", "unknown"]
OperationSettlementBasis = Literal[
    "provider",
    "stop_evidence",
    "local_uncertainty",
    "local_not_dispatched",
    "local_precheck_rejected",
    "remote_not_accepted",
]
OperationStatus = Literal[
    "pending",
    "succeeded",
    "failed",
    "cancelled",
    "unknown",
]
OperationTransitionStatus = Literal["applied", "duplicate", "stale", "conflict"]
_PENDING_OPERATION_STATUSES = {"pending"}
_TERMINAL_OPERATION_STATUSES = {"succeeded", "failed", "cancelled", "unknown"}


@dataclass(frozen=True)
class OperationRef:
    """Serializable reference to an operation owned by a later executor."""

    operation_id: str
    run_id: str
    kind: OperationKind
    status: OperationStatus
    operation_name: str
    target_id: str
    target_description: str | None = None
    decision_group_id: str | None = None
    decision_index: int | None = None
    idempotency_key: str | None = None
    device_id: str | None = field(default=None, metadata={"omit_none": True})
    dispatch_epoch: int | None = field(default=None, metadata={"omit_none": True})
    submitted_at: str | None = None
    updated_at: str | None = None
    effect_question: str | None = field(default=None, metadata={"omit_none": True})
    failure_response: DeviceFailureResponse | None = field(
        default=None, metadata={"omit_none": True}
    )
    recovery_of: str | None = field(default=None, metadata={"omit_none": True})

    @property
    def effect_options(self) -> tuple[str, ...]:
        """Bind the choice set to the App's original declaration."""
        if self.effect_question is not None:
            return ("completed", "not_completed", "unconfirmed")
        return ("completed", "unconfirmed")

    def __post_init__(self) -> None:
        _require_non_empty(self.operation_id, "OperationRef.operation_id")
        _require_non_empty(self.run_id, "OperationRef.run_id")
        _validate_kind(self.kind, "OperationRef.kind")
        if self.kind in {"approval", "human_task"} and (self.kind == "approval") != (
            self.operation_name == "guardrail_approval"
        ):
            raise ValueError("Only an approval Operation can settle guardrail approval.")
        if self.effect_question is not None:
            _require_non_empty(self.effect_question, "effect_question")
            if self.kind != "device" or len(self.effect_question.encode()) > 2048:
                raise ValueError("Invalid original device effect question.")
        _validate_status(self.status, "OperationRef.status")
        _require_non_empty(self.operation_name, "OperationRef.operation_name")
        _require_non_empty(self.target_id, "OperationRef.target_id")
        if self.target_description is not None:
            _require_non_empty(self.target_description, "OperationRef.target_description")
        if self.decision_group_id is not None:
            _require_non_empty(self.decision_group_id, "OperationRef.decision_group_id")
        if self.decision_index is not None and self.decision_index < 0:
            raise ValueError("OperationRef.decision_index must be non-negative.")
        if self.idempotency_key is not None:
            _require_non_empty(self.idempotency_key, "OperationRef.idempotency_key")
        if (self.device_id is None) != (self.dispatch_epoch is None):
            raise ValueError("OperationRef.device_id and dispatch_epoch must be provided together.")
        if self.device_id is not None:
            _require_non_empty(self.device_id, "OperationRef.device_id")
            if self.kind != "device":
                raise ValueError("Device binding evidence requires a device Operation.")
        if self.dispatch_epoch is not None and self.dispatch_epoch <= 0:
            raise ValueError("OperationRef.dispatch_epoch must be positive.")

    @classmethod
    def pending(
        cls,
        *,
        operation_id: str,
        run_id: str,
        kind: OperationKind,
        operation_name: str,
        target_id: str,
        target_description: str | None = None,
        decision_group_id: str | None = None,
        decision_index: int | None = None,
        idempotency_key: str | None = None,
    ) -> OperationRef:
        """Create the initial Harness reference for an accepted async operation."""

        return cls(
            operation_id=operation_id,
            run_id=run_id,
            kind=kind,
            status="pending",
            operation_name=operation_name,
            target_id=target_id,
            target_description=target_description,
            decision_group_id=decision_group_id,
            decision_index=decision_index,
            idempotency_key=idempotency_key,
        )


@dataclass(frozen=True)
class OperationRecord:
    """Canonical lifecycle and provider facts with an explicit local settlement basis.

    Local bases only describe unknown status; error remains a provider fact.
    Construction validates the basis without granting local update authority.
    """

    ref: OperationRef
    result: Mapping[str, object] = field(default_factory=dict)
    progress: Mapping[str, object] = field(default_factory=dict)
    error: StructuredError | None = None
    outcome: OperationOutcome | None = field(default=None, metadata={"omit_none": True})
    stop_confirmed: bool | None = field(default=None, metadata={"omit_none": True})
    source_evidence: OperationSourceEvidence | None = None
    software_invocation_exited: bool | None = field(default=None, metadata={"omit_none": True})
    settlement_basis: OperationSettlementBasis = field(
        default="provider", metadata={"required_json": True}
    )

    verified_stop: DeviceStopEvidence | None = field(default=None, metadata={"omit_none": True})
    deferred_stop: DeviceStopEvidence | None = field(default=None, metadata={"omit_none": True})
    abandoned: bool = False
    verified_effect: DeviceEffectVerification | None = field(
        default=None, metadata={"omit_none": True}
    )
    app_effect_inference: AppDeviceEffectInference | None = field(
        default=None, metadata={"omit_none": True}
    )
    device_query_read_digest: str | None = field(default=None, metadata={"omit_none": True})

    def __post_init__(self) -> None:
        if type(self.abandoned) is not bool or (self.abandoned and self.ref.kind != "tool"):
            raise ValueError("Only software Tool execution may be abandoned.")
        _validate_settlement_basis(self.settlement_basis, self.ref.status, self.ref.kind)
        _validate_execution_evidence(self, kind=self.ref.kind)
        if self.ref.kind == "tool" and self.software_invocation_exited is None:
            object.__setattr__(self, "software_invocation_exited", False)
        elif self.software_invocation_exited is not None and (
            self.ref.kind != "tool" or type(self.software_invocation_exited) is not bool
        ):
            raise ValueError("Invocation exit evidence belongs to the original software Tool.")
        if self.settlement_basis in {
            "local_not_dispatched",
            "local_precheck_rejected",
            "remote_not_accepted",
        }:
            if self.source_evidence is not None or self.software_invocation_exited:
                raise ValueError("Undispatched intent cannot carry original execution evidence.")
            if self.ref.kind != "tool" and (
                self.outcome != "none"
                or (self.ref.kind == "device" and self.stop_confirmed is not None)
            ):
                raise ValueError("Undispatched device intent requires local no-effect proof.")
        if self.settlement_basis == "remote_not_accepted":
            if (
                self.ref.dispatch_epoch is None
                or self.result
                or self.progress
                or self.verified_stop
                or self.deferred_stop
                or self.error is None
                or self.error.source != "robo_runtime"
                or not isinstance(self.error.details.get("original_request_digest"), str)
                or not re.fullmatch(
                    r"[a-f0-9]{64}", str(self.error.details.get("original_request_digest"))
                )
                or any(
                    not isinstance(self.error.details.get(key), str)
                    or not str(self.error.details[key]).strip()
                    for key in ("service_id", "robo_binding_id")
                )
            ):
                raise ValueError("Remote rejection requires original submission evidence.")
        if self.settlement_basis == "stop_evidence" and self.ref.kind != "device":
            raise ValueError("Physical stop evidence requires a device Operation.")
        if self.verified_stop is not None and (
            self.ref.kind != "device"
            or self.ref.status == "pending"
            or not self.stop_confirmed
            or self.source_evidence is None
            or self.source_evidence.terminal_confirmed is not True
            or self.verified_stop.final_revision != self.source_evidence.revision
            or self.verified_stop.binding_id != self.source_evidence.binding_id
        ):
            raise ValueError("Verified physical stop requires its sealed original device result.")
        if self.deferred_stop is not None and (
            self.ref.kind != "device" or self.verified_stop is not None
        ):
            raise ValueError("Deferred physical proof belongs to an unpaired device result.")
        _bound_execution_output(self)
        if self.verified_effect is not None and (
            not isinstance(self.verified_effect, DeviceEffectVerification)
            or not _device_effect_verification_matches(self, self.verified_effect)
        ):
            raise ValueError("Verified effect requires its exact sealed uncertain device record.")
        if self.app_effect_inference is not None and not _app_effect_inference_matches(
            self, self.app_effect_inference
        ):
            raise ValueError("App inference requires its exact sealed uncertain device record.")
        if self.verified_effect is not None and self.app_effect_inference is not None:
            raise ValueError("One original target cannot carry two accepted effect authorities.")
        if self.device_query_read_digest is not None and (
            self.ref.kind != "tool"
            or self.ref.status != "succeeded"
            or re.fullmatch(r"[0-9a-f]{64}", self.device_query_read_digest) is None
            or not isinstance(self.result.get("device_query"), Mapping)
            or self.device_query_read_digest
            != stable_json_hash({"device_query": self.result.get("device_query")})
        ):
            raise ValueError("Read witness requires its exact successful query envelope.")


@dataclass(frozen=True)
class OperationStatusUpdate:
    """Original execution evidence from a return, callback, explicit query, or Stop."""

    run_id: str
    operation_id: str
    kind: OperationKind
    status: OperationStatus
    result: Mapping[str, object] = field(default_factory=dict)
    progress: Mapping[str, object] = field(default_factory=dict)
    error: StructuredError | None = None
    outcome: OperationOutcome | None = field(default=None, metadata={"omit_none": True})
    stop_confirmed: bool | None = field(default=None, metadata={"omit_none": True})
    dispatch_epoch: int | None = field(default=None, metadata={"omit_none": True})
    idempotency_key: str | None = None
    updated_at: str | None = None
    source_evidence: OperationSourceEvidence | None = None

    remote_not_accepted: bool = False

    def __post_init__(self) -> None:
        if type(self.remote_not_accepted) is not bool:
            raise TypeError("Invalid remote decision.")
        _require_non_empty(self.run_id, "OperationStatusUpdate.run_id")
        _require_non_empty(self.operation_id, "OperationStatusUpdate.operation_id")
        _validate_kind(self.kind, "OperationStatusUpdate.kind")
        _validate_status(self.status, "OperationStatusUpdate.status")
        if self.idempotency_key is not None:
            _require_non_empty(self.idempotency_key, "OperationStatusUpdate.idempotency_key")
        _validate_execution_evidence(self, kind=self.kind)
        if self.kind != "device" and self.dispatch_epoch is not None:
            raise ValueError("Dispatch epoch belongs to a device Operation.")
        _bound_execution_output(self)
        if self.dispatch_epoch is not None and self.dispatch_epoch <= 0:
            raise ValueError("OperationStatusUpdate.dispatch_epoch must be positive.")


def operation_outcome_is_authoritative(record: OperationRecord) -> bool:
    """Require a concrete terminal status and a known effect for device work."""
    return record.ref.status in {"succeeded", "failed", "cancelled"} and (
        record.ref.kind == "tool" or record.outcome in {"none", "complete", "partial"}
    )


def operation_effect_verification_digest(record: OperationRecord) -> str:
    """Hash every original fact, including independent stop proof, excluding human effect proof."""
    payload = to_json_dict(record)
    payload.pop("verified_effect", None)
    payload.pop("app_effect_inference", None)
    return stable_json_hash(payload)


def effect_status_eligible(record: OperationRecord) -> bool:
    """Preserve terminal review and require original stop evidence for cancellations."""
    return record.ref.status in {"failed", "unknown"} or (
        record.ref.status == "cancelled" and operation_stop_observed_at(record) is not None
    )


def operation_stop_observed_at(record: OperationRecord) -> str | None:
    """Return the stop time bound to this original terminal or its independent proof."""
    if record.ref.kind != "device" or record.stop_confirmed is not True:
        return None
    if record.verified_stop is not None:
        return record.verified_stop.observed_at
    source = record.source_evidence
    if (
        record.settlement_basis == "provider"
        and record.ref.dispatch_epoch is not None
        and source is not None
        and source.terminal_confirmed is True
        and source.stop_confirmed is True
        and source.no_physical_effect is not True
        and source.dispatch_state == "ACCEPTED"
        and source.remote_status == f"OPERATION_STATUS_{record.ref.status.upper()}"
        and record.ref.status in {"failed", "cancelled", "unknown", "succeeded"}
        and source.native_task_ref
        and source.proof_digest
        and source.evidence_ref
    ):
        return source.observed_at
    return None


def _device_effect_verification_matches(
    record: OperationRecord, proof: DeviceEffectVerification
) -> bool:
    return (
        record.ref.kind == "device"
        and record.ref.device_id is not None
        and effect_status_eligible(record)
        and record.outcome == "unknown"
        and proof.outcome in record.ref.effect_options
        and proof.target_digest == operation_effect_verification_digest(record)
    )


def operation_effect_is_resolved(record: OperationRecord) -> bool:
    """Recognize an authoritative outcome or matching human proof without declaring success."""
    return (
        operation_outcome_is_authoritative(record)
        or (
            record.verified_effect is not None
            and _device_effect_verification_matches(record, record.verified_effect)
        )
        or (
            record.app_effect_inference is not None
            and _app_effect_inference_matches(record, record.app_effect_inference)
        )
    )


def _app_effect_inference_matches(record: OperationRecord, proof: AppDeviceEffectInference) -> bool:
    return (
        isinstance(proof, AppDeviceEffectInference)
        and record.ref.kind == "device"
        and (record.ref.run_id, record.ref.operation_id)
        == (proof.target_run_id, proof.target_operation_id)
        and record.ref.device_id is not None
        and record.ref.decision_group_id is not None
        and record.ref.decision_index is not None
        and proof.target_action_id
        == f"{record.ref.decision_group_id}:action:{record.ref.decision_index}"
        and effect_status_eligible(record)
        and record.outcome == "unknown"
        and proof.outcome in record.ref.effect_options
        and proof.target_digest == operation_effect_verification_digest(record)
    )


def apply_app_device_effect_inference(
    current: OperationRecord, operation: OperationRef, proof: AppDeviceEffectInference
) -> OperationTransition:
    """Attach one independently authorized App proof without changing provider facts.

    Exact retries are duplicates; a different proof or original binding conflicts.
    Runtime owns canonical query validation and current Control admission.
    """
    if (
        operation != current.ref
        or current.verified_effect is not None
        or not _app_effect_inference_matches(current, proof)
    ):
        return OperationTransition("conflict", current)
    if current.app_effect_inference is not None:
        return OperationTransition(
            "duplicate" if current.app_effect_inference == proof else "conflict", current
        )
    return OperationTransition("applied", replace(current, app_effect_inference=proof))


def operation_execution_is_stopped(record: OperationRecord) -> bool:
    """Return whether the original operation still owns execution work.

    Device state and physical evidence are independent. A returned failure
    with unknown business effect leaves its original evidence intact.
    """
    if record.settlement_basis == "local_not_dispatched":
        return True
    if record.ref.kind == "device":
        return record.ref.status != "pending"
    terminal = record.ref.status in {"succeeded", "failed", "cancelled"}
    if record.ref.kind == "tool":
        return terminal and record.software_invocation_exited is True
    return terminal


def requested_failure_response(record: OperationRecord) -> str | None:
    """Use only the provider signal chosen by the App on the original device proposal."""
    response = record.ref.failure_response
    if (
        response is not None
        and record.ref.kind == "device"
        and record.source_evidence is not None
        and record.settlement_basis == "provider"
        and record.verified_effect is None
        and (record.result.get(response.signal) or record.progress.get(response.signal))
    ):
        return response.capability
    return None


def device_execution_has_ended(record: OperationRecord) -> bool:
    """Require original execution evidence, independently of effect or human answers.

    A provider terminal transfers any remaining protocol work to the provider.
    Control still owns the local call, dispatch epoch and device users.
    """
    if record.ref.kind != "device" or record.ref.status == "pending":
        return False
    if record.settlement_basis in {
        "local_not_dispatched",
        "local_precheck_rejected",
        "remote_not_accepted",
    }:
        return True
    if record.verified_stop is not None:
        return True
    source = record.source_evidence
    return record.settlement_basis == "provider" and (
        record.stop_confirmed is True or (source is not None and source.terminal_confirmed is True)
    )


def operation_requires_settlement(record: OperationRecord) -> bool:
    """Select the original Run's outstanding effect reviews, not device execution owners."""
    if (
        record.ref.status in {"failed", "cancelled"}
        and record.settlement_basis == "provider"
        and record.source_evidence is not None
        and record.source_evidence.failure_origin == "command"
    ):
        return False
    return (
        record.ref.kind == "device"
        and record.ref.status != "pending"
        and (not operation_effect_is_resolved(record) or record.outcome == "partial")
    )


def device_result_is_confirmed(record: OperationRecord, *, physical: bool) -> bool:
    """Require a successful provider result and the original receipt for its effect."""
    source = record.source_evidence
    if (
        record.ref.kind != "device"
        or record.settlement_basis != "provider"
        or record.ref.status != "succeeded"
        or record.outcome != "complete"
        or record.error is not None
        or source is None
        or source.terminal_confirmed is not True
    ):
        return False
    if not physical:
        return source.no_physical_effect is True
    return source.no_physical_effect is not True


def operation_outcome_is_successful(record: OperationRecord) -> bool:
    """Return whether a physical outcome proves full or idempotent success."""

    return record.ref.status == "succeeded" and (
        record.outcome == "complete" or (record.ref.kind != "device" and record.outcome == "none")
    )


@dataclass(frozen=True)
class OperationTransition:
    """Deterministic arbitration result for one Operation update."""

    status: OperationTransitionStatus
    record: OperationRecord


def apply_device_effect_verification(
    current: OperationRecord, operation: OperationRef, proof: DeviceEffectVerification
) -> OperationTransition:
    """Attach independent proof to one exact uncertain device record.

    A stale identity, digest or ineligible record conflicts; exact retries are
    duplicates. Only verified_effect changes. Runtime validates human authority.
    """
    if (
        operation != current.ref
        or current.app_effect_inference is not None
        or not isinstance(proof, DeviceEffectVerification)
        or not _device_effect_verification_matches(current, proof)
    ):
        return OperationTransition("conflict", current)
    if current.verified_effect is not None:
        return OperationTransition(
            "duplicate" if current.verified_effect == proof else "conflict", current
        )
    return OperationTransition("applied", replace(current, verified_effect=proof))


def apply_device_query_read(
    current: OperationRecord,
    operation: OperationRef,
    result_digest: str,
    *,
    source_evidence: OperationSourceEvidence | None = None,
) -> OperationTransition:
    """Bind an accepted read, retaining newer canonical evidence for stale callbacks."""
    if (
        replace(
            current.ref,
            status=operation.status,
            submitted_at=operation.submitted_at,
            updated_at=operation.updated_at,
        )
        != operation
        or current.ref.kind != "tool"
    ):
        return OperationTransition("conflict", current)
    if source_evidence is not None and source_evidence != current.source_evidence:
        accepted = current.source_evidence
        if (
            accepted is not None
            and source_evidence.binding_id == accepted.binding_id
            and source_evidence.revision < accepted.revision
        ):
            return OperationTransition("stale", current)
        return OperationTransition("conflict", current)
    if (
        current.ref.status != "succeeded"
        or current.source_evidence is None
        or current.source_evidence.terminal_confirmed is not True
        or result_digest != stable_json_hash({"device_query": current.result.get("device_query")})
        or current.device_query_read_digest not in {None, result_digest}
    ):
        return OperationTransition("conflict", current)
    return OperationTransition(
        "applied" if current.device_query_read_digest is None else "duplicate",
        replace(current, device_query_read_digest=result_digest),
    )


def apply_operation_update(
    current: OperationRecord,
    update: OperationStatusUpdate,
) -> OperationTransition:
    """Apply original return/query evidence without provider calls or Run advancement."""

    ref = current.ref
    if update.run_id != ref.run_id:
        raise ValueError("OperationStatusUpdate.run_id does not match OperationRef.run_id.")
    if update.operation_id != ref.operation_id:
        raise ValueError(
            "OperationStatusUpdate.operation_id does not match OperationRef.operation_id."
        )
    if update.kind != ref.kind:
        raise ValueError("OperationStatusUpdate.kind does not match OperationRef.kind.")
    if update.dispatch_epoch != ref.dispatch_epoch:
        raise ValueError(
            "OperationStatusUpdate.dispatch_epoch does not match OperationRef.dispatch_epoch."
        )
    if update.idempotency_key is not None and update.idempotency_key != ref.idempotency_key:
        raise ValueError(
            "OperationStatusUpdate.idempotency_key does not match OperationRef.idempotency_key."
        )
    if (
        update.kind != "tool"
        and update.source_evidence is not None
        and update.stop_confirmed != update.source_evidence.stop_confirmed
        and (
            update.source_evidence.source_generation is not None
            or (update.stop_confirmed is True) != (update.source_evidence.stop_confirmed is True)
        )
    ):
        raise ValueError("OperationStatusUpdate.stop_confirmed conflicts with source evidence.")
    if update.status == "succeeded" and update.error is not None:
        raise ValueError("succeeded OperationStatusUpdate cannot include an error.")

    updated_ref = replace(ref, status=update.status, updated_at=update.updated_at)
    if update.remote_not_accepted:
        candidate = OperationRecord(
            ref=updated_ref,
            outcome=update.outcome,
            error=update.error,
            source_evidence=update.source_evidence,
            stop_confirmed=update.stop_confirmed,
            result=update.result,
            progress=update.progress,
            settlement_basis="remote_not_accepted",
        )
        return apply_operation_record(current, candidate)
    cumulative = (
        update.source_evidence is not None and update.source_evidence.source_generation is not None
    )
    error = update.error if cumulative else _operation_update_error(current, update)
    candidate = OperationRecord(
        ref=updated_ref,
        result=dict(update.result) if cumulative or update.result else dict(current.result),
        progress=dict(update.progress) if cumulative or update.progress else dict(current.progress),
        error=error,
        outcome=update.outcome,
        stop_confirmed=(
            update.stop_confirmed if cumulative else current.stop_confirmed or update.stop_confirmed
        ),
        source_evidence=update.source_evidence,
        software_invocation_exited=current.software_invocation_exited,
    )
    return apply_operation_record(current, candidate)


def apply_operation_record(
    current: OperationRecord,
    candidate: OperationRecord,
) -> OperationTransition:
    """Arbitrate records and settle stopped physical executions still marked pending.

    Stop evidence closes the wait, not the outcome: an unreported status becomes
    unknown and remains open to later authoritative results. Non-device work and
    already settled statuses retain their existing transition rules.
    """

    if (
        replace(current.ref, status=candidate.ref.status, updated_at=candidate.ref.updated_at)
        != candidate.ref
    ):
        raise ValueError("Operation immutable identity conflicts.")
    if (
        candidate.device_query_read_digest is not None
        and candidate.device_query_read_digest != current.device_query_read_digest
    ):
        return OperationTransition("conflict", current)
    if (
        candidate.verified_effect is not None
        and candidate.verified_effect != current.verified_effect
    ) or (
        candidate.app_effect_inference is not None
        and candidate.app_effect_inference != current.app_effect_inference
    ):
        return OperationTransition("conflict", current)
    if current.abandoned:
        return OperationTransition("stale", current)
    if current.settlement_basis == "remote_not_accepted":
        # Inbox stamps local commit time. The remote refusal carries no execution clock.
        same = _same_operation_record_fact(current, candidate)
        return OperationTransition("duplicate" if same else "conflict", current)
    if current.settlement_basis in {"local_not_dispatched", "local_precheck_rejected"}:
        return OperationTransition("duplicate" if current == candidate else "conflict", current)
    if candidate.settlement_basis == "remote_not_accepted":
        if (
            current.source_evidence is not None
            or current.stop_confirmed is not None
            or current.verified_stop
            or current.deferred_stop
            or current.result
            or current.progress
            or not (
                current.ref.status == "pending" or current.settlement_basis == "local_uncertainty"
            )
        ):
            return OperationTransition("conflict", current)
        return OperationTransition("applied", candidate)
    if candidate.settlement_basis == "local_precheck_rejected" and current.source_evidence:
        return OperationTransition("conflict", current)
    if candidate.verified_stop is not None and candidate.verified_stop != current.verified_stop:
        return OperationTransition("conflict", current)
    source_status = _source_transition_status(current, candidate)
    if source_status is not None:
        return OperationTransition(status=source_status, record=current)
    if (
        candidate.source_evidence is not None
        and candidate.source_evidence.dispatch_state == "ABORTED_BEFORE_SEND"
        and (current.stop_confirmed or current.deferred_stop is not None)
    ):
        return OperationTransition("conflict", current)
    if current.verified_stop is not None and candidate.source_evidence != current.source_evidence:
        return OperationTransition("conflict", current)
    if current.ref.kind != "tool":
        candidate = _normalize_operation_outcome(current, candidate)
        candidate = replace(
            candidate, stop_confirmed=current.stop_confirmed or candidate.stop_confirmed
        )
        candidate = _join_deferred_stop(current, candidate)
    elif current.software_invocation_exited:
        candidate = replace(candidate, software_invocation_exited=True)
    replay_status = _source_replay_status(current, candidate)
    if replay_status is not None:
        return OperationTransition(status=replay_status, record=current)
    if current.device_query_read_digest is not None:
        if (
            candidate.ref.status != "succeeded"
            or stable_json_hash({"device_query": candidate.result.get("device_query")})
            != current.device_query_read_digest
        ):
            return OperationTransition("conflict", current)
        candidate = replace(candidate, device_query_read_digest=current.device_query_read_digest)
    if current.verified_effect is not None or current.app_effect_inference is not None:
        return OperationTransition("conflict", current)
    if current.settlement_basis != "provider":
        if candidate.ref.status == "pending":
            candidate = replace(
                candidate,
                ref=replace(candidate.ref, status="unknown"),
                settlement_basis=current.settlement_basis,
            )
        local_status: OperationTransitionStatus = (
            "duplicate" if _same_operation_record_fact(current, candidate) else "applied"
        )
        return OperationTransition(
            local_status, current if local_status == "duplicate" else candidate
        )
    candidate = _merge_stopped_pending_record(current, candidate)
    ref = current.ref
    if ref.status == "pending":
        status: OperationTransitionStatus = (
            "duplicate" if _same_operation_record_fact(current, candidate) else "applied"
        )
        return OperationTransition(
            status=status,
            record=candidate if status == "applied" else current,
        )
    if candidate.ref.status == "pending":
        return OperationTransition(status="stale", record=current)
    if ref.status == "unknown":
        if candidate.ref.status in {"succeeded", "failed", "cancelled"}:
            return OperationTransition(status="applied", record=candidate)
        return _same_terminal_transition(current, candidate)
    if candidate.ref.status == "unknown":
        return OperationTransition(status="stale", record=current)
    if candidate.ref.status != ref.status:
        return OperationTransition(status="conflict", record=current)
    return _same_terminal_transition(current, candidate)


def _normalize_operation_outcome(
    current: OperationRecord, candidate: OperationRecord
) -> OperationRecord:
    """Keep omitted facts without promoting running evidence to final certainty."""
    if candidate.outcome is not None:
        return candidate
    has_provider_outcome = (
        current.settlement_basis == "provider" and current.ref.status != "pending"
    )
    effect = current.outcome if candidate.ref.status == "pending" or has_provider_outcome else None
    if candidate.ref.status != "pending" and effect is None:
        effect = "unknown"
    return replace(candidate, outcome=effect)


def apply_operation_not_dispatched(
    current: OperationRecord, *, occurred_at: str, error: StructuredError | None = None
) -> OperationTransition:
    """Retain an original intent whose Control owner proved permanently unclaimed."""
    if current.abandoned:
        return OperationTransition("stale", current)
    if current.settlement_basis == "local_not_dispatched":
        return OperationTransition("duplicate", current)
    if current.ref.status != "pending" or current.source_evidence is not None:
        return OperationTransition("conflict", current)
    return OperationTransition(
        "applied",
        replace(
            current,
            ref=replace(
                current.ref,
                status="failed" if current.ref.kind == "delegation" else "cancelled",
                updated_at=occurred_at,
            ),
            error=error if error is not None else current.error,
            outcome="none" if current.ref.kind != "tool" else None,
            stop_confirmed=True if current.ref.kind not in {"tool", "device"} else None,
            settlement_basis="local_not_dispatched",
        ),
    )


def apply_operation_local_uncertainty(
    current: OperationRecord, *, updated_at: str | None = None
) -> OperationTransition:
    """Close a locally unobservable invocation without changing provider facts.

    Runtime must prove original invoke/cancel ownership or current Recovery query authority.
    A local failure cannot downgrade an already settled provider outcome.
    """
    if current.ref.status != "pending":
        return OperationTransition("stale", current)
    return OperationTransition(
        "applied",
        replace(
            current,
            ref=replace(current.ref, status="unknown", updated_at=updated_at),
            settlement_basis="local_uncertainty",
        ),
    )


def apply_retained_operation_stop(
    current: OperationRecord, *, updated_at: str | None = None
) -> OperationTransition:
    """Normalize existing physical stop evidence without adding a stop fact.

    The caller proves current Recovery authority. Only the latest canonical
    pending record with an accepted stop can acquire the stop_evidence basis.
    """
    if (
        current.ref.status != "pending"
        or current.ref.device_id is None
        or not current.stop_confirmed
    ):
        return OperationTransition("stale", current)
    candidate = replace(current, ref=replace(current.ref, updated_at=updated_at))
    return OperationTransition("applied", _merge_stopped_pending_record(current, candidate))


def apply_device_stop_evidence(
    current: OperationRecord,
    operation: OperationRef,
    proof: DeviceStopEvidence | DeviceCloseEvidence,
) -> OperationTransition:
    """Join an independently verified stop to its sealed source result inside one commit."""
    ref = current.ref
    source = current.source_evidence
    if isinstance(proof, DeviceCloseEvidence):
        # A binding summary is not a per-operation stop receipt.
        if (
            source is None
            or source.binding_id != proof.binding_id
            or source.source_generation != proof.source_generation
            or source.stop_confirmed is not True
            or not current.stop_confirmed
            or proof.close_phase != "CLOSED"
            or not proof.physical_stop_confirmed
            or ref.device_id != proof.device_id
            or operation != ref
        ):
            return OperationTransition("conflict", current)
        return OperationTransition("duplicate", current)
    if (
        ref.kind != "device"
        or ref.device_id is None
        or ref
        != replace(
            operation,
            status=ref.status,
            updated_at=ref.updated_at,
            submitted_at=operation.submitted_at or ref.submitted_at,
        )
    ):
        return OperationTransition("conflict", current)
    if source is not None and source.dispatch_state == "ABORTED_BEFORE_SEND":
        return OperationTransition("conflict", current)
    if source is not None and source.binding_id != proof.binding_id:
        return OperationTransition("conflict", current)
    if source is None or source.revision < proof.final_revision:
        if current.deferred_stop is not None:
            return OperationTransition(
                "duplicate" if current.deferred_stop == proof else "conflict", current
            )
        return OperationTransition("applied", replace(current, deferred_stop=proof))
    if (
        ref.status == "pending"
        or source.terminal_confirmed is not True
        or source.revision != proof.final_revision
    ):
        return OperationTransition("conflict", current)
    if current.verified_stop is not None:
        return OperationTransition(
            "duplicate" if current.verified_stop == proof else "conflict", current
        )
    return OperationTransition(
        "applied", replace(current, stop_confirmed=True, verified_stop=proof, deferred_stop=None)
    )


def _join_deferred_stop(current: OperationRecord, candidate: OperationRecord) -> OperationRecord:
    """Join proof that arrived before its exact terminal provider source."""
    proof = current.deferred_stop
    if proof is None:
        return candidate
    source = candidate.source_evidence
    if (
        source is None
        or source.binding_id == proof.binding_id
        and source.revision < proof.final_revision
    ):
        return replace(candidate, deferred_stop=proof)
    if (
        source.binding_id == proof.binding_id
        and source.revision == proof.final_revision
        and source.terminal_confirmed is True
        and candidate.ref.status != "pending"
    ):
        return replace(candidate, stop_confirmed=True, verified_stop=proof)
    return candidate


def _merge_stopped_pending_record(
    current: OperationRecord,
    candidate: OperationRecord,
) -> OperationRecord:
    """Retain new stop evidence even when its accompanying pending status is stale."""

    if (
        candidate.ref.status != "pending"
        or current.ref.device_id is None
        or not candidate.stop_confirmed
    ):
        return candidate
    if current.ref.status == "pending":
        return replace(
            candidate,
            ref=replace(candidate.ref, status="unknown"),
            outcome=candidate.outcome if candidate.outcome is not None else "unknown",
            settlement_basis="stop_evidence",
        )
    if current.stop_confirmed and candidate.source_evidence is None:
        return candidate
    return replace(
        current,
        stop_confirmed=True,
        source_evidence=candidate.source_evidence,
        ref=replace(current.ref, updated_at=candidate.ref.updated_at),
    )


def _operation_update_error(
    current: OperationRecord,
    update: OperationStatusUpdate,
) -> StructuredError | None:
    """Select an update error without carrying pending diagnostics into a terminal fact."""

    if update.error is not None:
        return update.error
    if update.status == "pending":
        return current.error
    if (
        current.settlement_basis == "provider"
        and current.ref.status == update.status
        and update.status != "pending"
    ):
        return current.error
    return None


def operation_record_payload(record: OperationRecord) -> dict[str, object]:
    """Return the JSON-safe event payload for one operation record."""

    payload: dict[str, object] = {
        "operation_id": record.ref.operation_id,
        "kind": record.ref.kind,
        "status": record.ref.status,
        "operation_name": record.ref.operation_name,
        "target_id": record.ref.target_id,
        "settlement_basis": record.settlement_basis,
    }
    if record.ref.effect_question is not None:
        payload["effect_question"] = record.ref.effect_question
    if record.ref.failure_response is not None:
        payload["failure_response"] = to_json_dict(record.ref.failure_response)
    if record.ref.recovery_of is not None:
        payload["recovery_of"] = record.ref.recovery_of
    if record.ref.target_description is not None:
        payload["target_description"] = record.ref.target_description
    if record.ref.device_id is not None:
        payload["device_id"] = record.ref.device_id
        payload["dispatch_epoch"] = record.ref.dispatch_epoch
    if record.result or (record.source_evidence and record.source_evidence.result_present):
        payload["result"] = dict(record.result)
    if record.progress or (record.source_evidence and record.source_evidence.progress_present):
        payload["progress"] = dict(record.progress)
    if record.error is not None:
        payload["error"] = {
            "code": record.error.code,
            "message": record.error.message,
        }
    if record.source_evidence is not None:
        payload["source_evidence"] = to_json_dict(record.source_evidence)
    if record.verified_effect is not None:
        payload["verified_effect"] = to_json_dict(record.verified_effect)
    if record.app_effect_inference is not None:
        payload["app_effect_inference"] = to_json_dict(record.app_effect_inference)
    if record.device_query_read_digest is not None:
        payload["device_query_read_digest"] = record.device_query_read_digest
    if record.ref.kind != "tool":
        if record.stop_confirmed is not None:
            payload["stop_confirmed"] = record.stop_confirmed
        if record.outcome is not None:
            payload["outcome"] = record.outcome
    elif record.ref.kind == "tool":
        payload["software_invocation_exited"] = record.software_invocation_exited
        payload["abandoned"] = record.abandoned
    return payload


def _same_terminal_transition(
    current: OperationRecord,
    candidate: OperationRecord,
) -> OperationTransition:
    if _same_operation_record_fact(current, candidate):
        return OperationTransition(status="duplicate", record=current)
    if _is_effect_refinement(current, candidate):
        return OperationTransition(status="applied", record=candidate)
    return OperationTransition(status="conflict", record=current)


def _dispatch_advances(
    accepted: OperationSourceEvidence, incoming: OperationSourceEvidence
) -> bool:
    """A reserved command can be withdrawn before publication, never after a receipt."""
    if accepted.dispatch_state in {"PENDING", "MAY_HAVE_SENT"}:
        if incoming.dispatch_state == "ABORTED_BEFORE_SEND":
            return accepted.proof_digest is None and accepted.basis == "unresolved"
        if accepted.dispatch_state == "PENDING":
            return incoming.dispatch_state is not None
        return incoming.command_id == accepted.command_id
    return (incoming.dispatch_state, incoming.command_id) == (
        accepted.dispatch_state,
        accepted.command_id,
    )


def _source_transition_status(
    current: OperationRecord,
    candidate: OperationRecord,
) -> OperationTransitionStatus | None:
    """Check source ordering before any business refinement or stop merging."""
    accepted = current.source_evidence
    incoming = candidate.source_evidence
    if accepted is None:
        return None
    if incoming is None:
        return "stale"
    if incoming.binding_id != accepted.binding_id:
        return "conflict"
    if incoming.revision < accepted.revision:
        return "stale"
    if incoming.revision == accepted.revision:
        return None if incoming == accepted else "conflict"
    if accepted.source_generation is not None and (
        incoming.source_generation != accepted.source_generation
        or incoming.device_source_generation != accepted.device_source_generation
        or incoming.behavior_digest != accepted.behavior_digest
        or not _dispatch_advances(accepted, incoming)
        or (
            accepted.native_task_ref is not None
            and incoming.native_task_ref != accepted.native_task_ref
        )
        or (accepted.terminal_confirmed is True and incoming.terminal_confirmed is not True)
        or (accepted.stop_confirmed is True and incoming.stop_confirmed is not True)
        or (accepted.no_physical_effect is True and incoming.no_physical_effect is not True)
        or (accepted.result_present is True and incoming.result_present is not True)
    ):
        return "conflict"
    return None


def _source_replay_status(
    current: OperationRecord, candidate: OperationRecord
) -> OperationTransitionStatus | None:
    """Compare same-source replays after the canonical effect/stop normalization."""
    accepted = current.source_evidence
    incoming = candidate.source_evidence
    if accepted is not None and incoming is not None and incoming.revision == accepted.revision:
        if current.settlement_basis != "provider" and candidate.ref.status == "pending":
            # The digest already acknowledges this remote fact; local observation
            # exhaustion must neither revive pending work nor reject its replay.
            return "duplicate"
        normalized = _merge_stopped_pending_record(current, candidate)
        if _same_operation_fact(current, normalized):
            return "duplicate"
        return "conflict"
    return None


def _same_operation_record_fact(left: OperationRecord, right: OperationRecord) -> bool:
    """Include accepted source watermarks in record equality, not outcome gates."""
    return (
        _same_operation_fact(left, right)
        and left.source_evidence == right.source_evidence
        and left.deferred_stop == right.deferred_stop
        and left.verified_stop == right.verified_stop
    )


def _same_operation_fact(left: OperationRecord, right: OperationRecord) -> bool:
    return (
        left.ref.status == right.ref.status
        and left.settlement_basis == right.settlement_basis
        and _operation_business_fact(left) == _operation_business_fact(right)
        and left.outcome == right.outcome
        and left.stop_confirmed == right.stop_confirmed
        and left.software_invocation_exited == right.software_invocation_exited
    )


def _is_effect_refinement(current: OperationRecord, candidate: OperationRecord) -> bool:
    return (
        current.ref.status == candidate.ref.status
        and current.settlement_basis == candidate.settlement_basis
        and _operation_business_fact(current) == _operation_business_fact(candidate)
        and (
            current.outcome == candidate.outcome
            or (current.outcome is None and candidate.outcome == "unknown")
            or (
                current.outcome in {None, "unknown"}
                and candidate.outcome in {"none", "complete", "partial"}
            )
        )
        and (not current.stop_confirmed or candidate.stop_confirmed is True)
    )


def _operation_business_fact(record: OperationRecord) -> str:
    """Compare JSON types exactly, including nested error details and progress."""
    return stable_json_hash(
        {"result": record.result, "progress": record.progress, "error": to_json_value(record.error)}
    )


def _validate_kind(value: str, field_name: str) -> None:
    if value not in {"tool", "device", "delegation", "approval", "human_task"}:
        raise ValueError(f"Unsupported {field_name}: {value}")


def _validate_status(value: str, field_name: str) -> None:
    if value not in _PENDING_OPERATION_STATUSES | _TERMINAL_OPERATION_STATUSES:
        raise ValueError(f"Unsupported {field_name}: {value}")


def _validate_outcome(value: str | None, field_name: str) -> None:
    if value is not None and value not in {"none", "complete", "partial", "unknown"}:
        raise ValueError(f"Unsupported {field_name}: {value}")


def _require_non_empty(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")


def _validate_execution_evidence(
    value: OperationRecord | OperationStatusUpdate, *, kind: OperationKind
) -> None:
    source_stop = value.source_evidence.stop_confirmed if value.source_evidence else None
    if kind == "tool":
        if value.outcome is not None or value.stop_confirmed is not None or source_stop is not None:
            raise ValueError(
                "A software Tool Operation carries no physical effect or stop evidence."
            )
        return
    _validate_outcome(value.outcome, "Operation.outcome")
    source = value.source_evidence
    if kind == "device" and source is not None and source.source_generation is not None:
        if (value.result and not source.result_present) or (
            value.progress and not source.progress_present
        ):
            raise ValueError("Device payload differs from original presence.")
        validate_operation_facts(
            status=source.remote_status.removeprefix("OPERATION_STATUS_"),
            outcome=(value.outcome or "").upper(),
            terminal_confirmed=source.terminal_confirmed,
            stop_confirmed=source.stop_confirmed,
            no_physical_effect=source.no_physical_effect,
            dispatch_state=source.dispatch_state,
            has_result=source.result_present is True,
            has_error=value.error is not None,
        )
    if value.stop_confirmed is None and kind != "device":
        object.__setattr__(value, "stop_confirmed", False)
    elif value.stop_confirmed is not None and type(value.stop_confirmed) is not bool:
        raise TypeError("stop_confirmed must be a bool.")


def _validate_settlement_basis(value: str, status: OperationStatus, kind: OperationKind) -> None:
    if value in {"local_precheck_rejected", "remote_not_accepted"}:
        if kind != "device" or status != "failed":
            raise ValueError("A submission rejection requires a failed device operation.")
        return
    if value not in {"provider", "stop_evidence", "local_uncertainty", "local_not_dispatched"}:
        raise ValueError(f"Unsupported OperationRecord.settlement_basis: {value}")
    if value == "local_not_dispatched":
        expected = "failed" if kind == "delegation" else "cancelled"
        if status != expected:
            raise ValueError("Unclaimed local invocation must retain its exact intent status.")
        return
    if value != "provider" and status != "unknown":
        raise ValueError("Local Operation settlement basis requires unknown status.")


def _bound_execution_output(value: OperationRecord | OperationStatusUpdate) -> None:
    """Retain original control evidence when external output exceeds its budget."""
    try:
        business = {
            "result": to_json_value(value.result),
            "progress": to_json_value(value.progress),
            "error": to_json_value(value.error),
        }
        if evidence_size(business) <= MAX_EXECUTION_OUTPUT_BYTES:
            return
        details = EvidenceLimitError(business, MAX_EXECUTION_OUTPUT_BYTES).details()
        diagnostic = StructuredError(
            "execution.output_limit",
            "Execution output exceeded its retained evidence budget.",
            details=details,
        )
    except (ValueError, TypeError, UnicodeError, RecursionError):
        from lagrange_os.common.hashing import stable_json_hash

        details = {"reason": "unsupported_output"}
        try:
            details["digest"] = stable_json_hash(
                {
                    "result": value.result,
                    "progress": value.progress,
                    "error": to_json_value(value.error),
                }
            )
        except (ValueError, TypeError, UnicodeError, RecursionError):
            pass
        diagnostic = StructuredError(
            "execution.output_invalid",
            "Execution output is not valid retained evidence.",
            details=details,
        )
    if (isinstance(value, OperationRecord) and value.settlement_basis == "remote_not_accepted") or (
        isinstance(value, OperationStatusUpdate) and value.remote_not_accepted
    ):
        raise ValueError("Remote refusal evidence cannot be omitted.")
    object.__setattr__(
        value,
        "result",
        {
            "evidence_omitted": details,
            "contract_error": to_json_dict(diagnostic),
        },
    )
    object.__setattr__(value, "progress", {})
    # A succeeded provider fact cannot carry an error; the neutral diagnostic
    # remains in its bounded result while physical status/effect/stop stay exact.
    if value.error is not None:
        object.__setattr__(value, "error", diagnostic)
