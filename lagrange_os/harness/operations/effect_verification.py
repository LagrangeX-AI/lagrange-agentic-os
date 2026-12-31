"""Independent human observations of a sealed, uncertain physical effect."""

import re
from dataclasses import dataclass
from typing import Literal

from lagrange_os.common.operation_evidence import OperationSourceEvidence
from lagrange_os.common.time import normalize_iso


@dataclass(frozen=True)
class DeviceEffectVerification:
    """Bind a human outcome to the exact original device record and recovery fence.

    Construction validates identities, SHA-256 digests and canonical time without
    I/O. Runtime owns authorization of the human source and recovery generation.
    Invalid values raise TypeError or ValueError.
    """

    root_run_id: str
    generation: int
    fence_revision: int
    request_id: str
    human_operation_id: str
    target_digest: str
    outcome: Literal["completed", "not_completed"]
    verified_at: str
    human_source: OperationSourceEvidence

    def __post_init__(self) -> None:
        for name in ("root_run_id", "request_id", "human_operation_id"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"DeviceEffectVerification.{name} must be non-empty.")
        for name in ("generation", "fence_revision"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"DeviceEffectVerification.{name} must be a positive integer.")
        if not isinstance(self.human_source, OperationSourceEvidence):
            raise TypeError("Device effect verification requires typed human source evidence.")
        for digest in (self.target_digest, self.human_source.digest):
            if type(digest) is not str or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError("Device effect verification requires SHA-256 digests.")
        if self.outcome not in {"completed", "not_completed"}:
            raise ValueError("Unsupported device effect verification outcome.")
        object.__setattr__(
            self,
            "verified_at",
            normalize_iso(self.verified_at, "DeviceEffectVerification.verified_at"),
        )


@dataclass(frozen=True)
class DeviceEffectInferenceContext:
    """Detached current original binding, not an execution or submission authority.

    Submit must revalidate every field against current Control and canonical facts.
    """

    root_run_id: str
    target_run_id: str
    target_operation_id: str
    target_action_id: str
    target_digest: str
    generation: int
    fence_revision: int


@dataclass(frozen=True)
class AppDeviceEffectInference:
    """App-owned inference from one actual canonical read-only device query.

    This separate proof never attributes an App decision to a human or provider.
    Runtime validates query ancestry, original dispatch and current fence on admission.
    """

    inference_id: str
    root_run_id: str
    target_run_id: str
    target_operation_id: str
    target_action_id: str
    target_digest: str
    query_run_id: str
    query_operation_id: str
    query_action_id: str
    query_digest: str
    query_record_digest: str
    query_source: OperationSourceEvidence
    inference_digest: str
    outcome: Literal["completed", "not_completed"]
    generation: int
    fence_revision: int
    verified_at: str

    def __post_init__(self) -> None:
        for name in (
            "inference_id",
            "root_run_id",
            "target_run_id",
            "target_operation_id",
            "target_action_id",
            "query_run_id",
            "query_operation_id",
            "query_action_id",
        ):
            if type(getattr(self, name)) is not str or not getattr(self, name).strip():
                raise ValueError(f"AppDeviceEffectInference.{name} must be non-empty.")
        for name in ("generation", "fence_revision"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"AppDeviceEffectInference.{name} must be positive.")
        for name in ("target_digest", "query_digest", "query_record_digest", "inference_digest"):
            if (
                not isinstance(getattr(self, name), str)
                or re.fullmatch(r"[0-9a-f]{64}", getattr(self, name)) is None
            ):
                raise ValueError(f"AppDeviceEffectInference.{name} requires SHA-256.")
        if self.outcome not in {"completed", "not_completed"}:
            raise ValueError("Unconfirmed App inference cannot resolve an effect.")
        if not isinstance(self.query_source, OperationSourceEvidence):
            raise TypeError("App inference requires the original typed query source.")
        object.__setattr__(
            self, "verified_at", normalize_iso(self.verified_at, "inference.verified_at")
        )
