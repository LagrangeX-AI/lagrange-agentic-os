"""Narrow world reading and observation capabilities, independent of execution reports."""

from __future__ import annotations

from typing import Protocol

from lagrange_os.world_state.observation import (
    Observation,
    ObservationAuthority,
    ObservationContext,
    ObservationReceipt,
)
from lagrange_os.world_state.state import WorldState


class ScopedWorldStateReader(Protocol):
    """Read only facts this caller may observe; visibility grants no execution."""

    def get_world_state(self) -> WorldState:
        """Read current groups and their original provenance without resampling."""
        ...


class ObservationSink(Protocol):
    """Submit original samples through fixed Runtime-owned observation authority."""

    def report(self, observation: Observation) -> ObservationReceipt:
        """Return item-level admission; accepted is not durable or world-visible."""
        ...

    def authorities(self) -> tuple[ObservationAuthority, ...]:
        """Snapshot original grants while this capability is open and authorized.

        A provider must persist its trusted mapping before allowing sampling.
        The returned values never restore execution permission after revocation.
        """
        ...

    def close(self) -> None:
        """Seal this producer's admission without abandoning accepted items."""
        ...


class ObservationSinkFactory(Protocol):
    """Create a handle from trusted Run/device authorization, never live world IDs."""

    def __call__(
        self, action_id: str | None, allowed_device_ids: frozenset[str]
    ) -> ObservationSink:
        """Bind the original Run and optional Action to the permitted devices."""
        ...


class ObservationReceiver(Protocol):
    """Receive an original sample within its caller's remaining delivery allowance."""

    def record_observation(
        self, observation: Observation, *, context: ObservationContext, timeout_s: float
    ) -> ObservationReceipt:
        """Correlate durable/pending/rejection; memory acceptance is not durable handoff."""
        ...


class WorldStateService(ObservationReceiver, Protocol):
    """Read one fixed Scene/epoch and accept observations without registration authority."""

    def get_world_state(self) -> WorldState:
        """Read current world facts; no Run or external Run binding is required."""
        ...

    def refresh_world_state(self, request_id: str) -> WorldState:
        """Re-read world facts without claiming a new physical sample was taken."""
        ...
