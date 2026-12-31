"""Verifiable cleanup evidence returned by a physical device adapter.

Runtime cannot derive that a driver stopped from the absence of an exception:
a bounded join can return while the worker is still alive, and a method that
does not exist proves nothing at all. So a provider states what it actually
finished, and anything it does not state stays unconfirmed.

The value covers one physical adapter and, when present, its original source
binding. Scene allocation and release remain with the caller.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from lagrange_os.common.operation_evidence import DeviceCloseEvidence
from lagrange_os.common.time import normalize_iso, now, parse_iso


@dataclass(frozen=True)
class DeviceCleanupContext:
    """Original cleanup budget and completion notification, never execution authority.

    On the original close worker, call ``admit_step(False)`` before the first
    necessary step for a verified frozen target or lifecycle stage. Repeating an
    unfinished step, including a local adoption or a query without new evidence,
    requires ``admit_step(True)`` and consumes the shared retry allowance. A denied
    step cannot start. All waits obey ``deadline_at``. Reading the original Future
    needs no admission. Progress only requests another evidence pass.
    A safely releasable local channel may start its one original shutdown after
    the RPC budget expires; its actual Future and Thread remain owned, and this
    context never grants an unbounded wait.

    Local cleanup retires the adapter without releasing its original binding.
    Scene cleanup still needs the caller's authority for that exact binding.
    """

    deadline_at: str
    admit_step: Callable[[bool], bool]
    notify_progress: Callable[[], None]
    scope: Literal["local", "scene"] = "local"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "deadline_at", normalize_iso(self.deadline_at, "cleanup.deadline_at")
        )

        if self.scope not in ("local", "scene"):
            raise ValueError("Unknown device cleanup scope.")

    def remaining_s(self) -> float:
        """Return the original remaining wait without renewing its deadline."""
        return max(
            0.0, (parse_iso(self.deadline_at, "cleanup.deadline_at") - now()).total_seconds()
        )


@dataclass(frozen=True)
class DeviceCleanupResult:
    """What one physical adapter proved it finished during ``close()``.

    Each field is a positive claim: ``True`` means the adapter observed that
    resource end, not that nothing raised. A provider that cannot observe one
    of them leaves it ``False``. Physical stop and remote binding evidence
    are independent of local retirement. ``reporting_stopped`` plus
    ``callbacks_drained`` also proves that every original final result has been
    delivered or explicitly handed off: an empty callback stack with unacknowledged
    final deliveries is not drained. Runtime may then retire those original reporters.
    Without a binding receipt, claim ``no_physical_effect`` only when initialization
    was never sent and local control was revoked. An uncertain send is never
    evidence of a physical stop or an externally released binding.
    """

    reporting_stopped: bool = False
    callbacks_drained: bool = False
    connection_closed: bool = False
    binding_close: DeviceCloseEvidence | None = None
    control_revoked: bool = False
    no_physical_effect: bool = False
    physical_stop_confirmed: bool = False

    def __post_init__(self) -> None:
        # Every field must be a real bool. A truthy placeholder such as the
        # string "false" would otherwise be read as a positive claim and settle
        # a device that never stopped, which is the exact failure this value
        # exists to prevent.
        if self.binding_close is not None and not isinstance(
            self.binding_close, DeviceCloseEvidence
        ):
            raise TypeError("Invalid binding close evidence.")
        for name in (
            "reporting_stopped",
            "callbacks_drained",
            "connection_closed",
            "control_revoked",
            "no_physical_effect",
            "physical_stop_confirmed",
        ):
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise TypeError(f"DeviceCleanupResult.{name} must be a bool.")

    @property
    def fully_settled(self) -> bool:
        """Return whether the provider's local resources have retired."""

        return self.reporting_stopped and self.callbacks_drained and self.connection_closed
