"""Control intake and committed business outcome are independently observable."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lagrange_os.harness.session.run import RunStatus


@dataclass(frozen=True)
class RunCancelReceipt:
    """Immediate local acceptance; a pending ending decision is never reported as cancelled."""

    run_id: str
    control_accepted: bool
    ending_decision_pending: bool
    committed_terminal_status: Literal["succeeded", "failed", "cancelled"] | None
    cleanup_complete: bool


@dataclass(frozen=True)
class RunProgress:
    """Confirmed business progress alongside local control and original settlement duty."""

    run_id: str
    committed_status: RunStatus
    control_blocked: bool
    ending_decision_pending: bool
    cleanup_complete: bool


@dataclass(frozen=True)
class RootSlotForceReleaseReceipt:
    """Audited result of an operator-confirmed force release of an occupied root slot."""

    released: bool
    released_root_run_id: str | None
    detached_run_ids: tuple[str, ...]
    released_device_ids: tuple[str, ...]
    reason: str
    released_at: str


@dataclass(frozen=True)
class DeviceFenceForceClearReceipt:
    """Audited result of an operator-confirmed force clear of stuck device fences."""

    device_id: str
    cleared_fence_reasons: tuple[str, ...]
    remaining_fence_reasons: tuple[str, ...]
    fenced: bool
    ready: bool
    fence_revision: int
    reason: str
    cleared_at: str


@dataclass(frozen=True)
class RootAdmission:
    """Point-in-time local admission proof. Actual Start must still recheck under Control."""

    ready: bool
    root_run_id: str | None
    blocker: str | None


@dataclass(frozen=True)
class RunResetProgress:
    """Facts for one sealed root. Software retirement is separate from external authority."""

    runtime_instance_id: str
    root_run_id: str | None
    execution_generation: int
    runtime_revision: int
    run_ids: tuple[str, ...]
    registration_pending: bool
    not_started: bool
    tree_exited: bool
    slot_released: bool
    slot_owner_id: str | None
