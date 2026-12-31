"""Runtime-owned operation authority exposed to generic physical adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Protocol

from lagrange_os.common.operation_evidence import DeviceCloseEvidence, DeviceStopEvidence
from lagrange_os.device_api.contracts.capabilities import (
    CapabilityExecutionContext,
    CapabilityResult,
)
from lagrange_os.world_state import ObservationSink, WorldState


@dataclass(frozen=True)
class DeviceOperationReceipt:
    """Canonical acceptance result; a temporary failure must never be acknowledged.

    The result is the current original-operation projection, not a new ledger.
    accepted_revision is the highest persisted source revision, when available.
    """

    status: Literal["accepted", "duplicate", "superseded", "rejected", "temporary_failure"]
    result: CapabilityResult | None = None
    accepted_revision: int | None = None


class DeviceOperationContext(Protocol):
    """Scoped authority for one immutable dispatch, owned and revoked by Runtime.

    Providers must retain this context's identity for query, cancel and reporting.
    Runtime rejects unauthorized reads/writes; reporting final evidence can remain
    available after ordinary context work is sealed. Objects are never serialized.
    """

    @property
    def context_id(self) -> str:
        """Return the opaque reference visible to the remote provider."""
        ...

    @property
    def execution(self) -> CapabilityExecutionContext:
        """Return the original immutable execution identity."""
        ...

    @property
    def read_only_query(self) -> bool:
        """Identify Runtime-issued query authority without granting any Stop authority.

        Only the restricted query context returns True. Consumers treat an absent
        property as False; ordinary same-name device Actions retain Stop duties.
        """
        ...

    @property
    def device_id(self) -> str:
        """Return the actual physical device authorized for this dispatch."""
        ...

    @property
    def trace_context(self) -> Mapping[str, str]:
        """Return the original standard diagnostic carrier, independent from authority."""
        ...

    def get_world_state(self) -> WorldState:
        """Read only the WorldState view authorized for this operation."""
        ...

    def observations(self) -> ObservationSink:
        """Acquire a short-lived observation sink governed and tracked by Runtime."""
        ...

    def bind_stop_request(
        self,
        kind: Literal["cancel", "close"],
        request_id: str,
        binding_id: str,
        source_generation: str,
    ) -> None:
        """Bind the adapter's original outbound stop identity before submitting it."""
        ...

    def report_close_stop(self, proof: DeviceCloseEvidence) -> DeviceOperationReceipt:
        """Check the original binding Close against an already proven stop."""
        ...

    def report_verified_stop(self, proof: DeviceStopEvidence) -> DeviceOperationReceipt:
        """Join a native proof to its original command and already accepted final revision."""
        ...

    def report(self, result: CapabilityResult) -> DeviceOperationReceipt:
        """Append the original evidence; re-offer it on pending receipt or storage failure."""
        ...
