"""Bind incoming anomalies to original local ownership before slow provider reads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.runtime.control import DeviceLease

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


@dataclass(frozen=True)
class AnomalyLocation:
    """One ingress routing decision; later device owners never replace this original route."""

    run_id: str | None
    root_run_id: str | None
    device_owner: DeviceLease | None = None

    def original(
        self,
        affected_operations: tuple[tuple[str, str, str, int], ...] = (),
        affected_run_ids: tuple[str, ...] = (),
        *,
        contained: bool = True,
    ) -> dict[str, object]:
        """Project the fixed ingress route and, when contained, its affected identities."""
        owner = self.device_owner
        route: dict[str, object] = {
            "run_id": self.run_id,
            "root_run_id": self.root_run_id,
            "device_id": owner.device_id if owner else None,
            "dispatch_epoch": owner.dispatch_epoch if owner else None,
        }
        if not contained:
            return route
        route.update(
            {
                "affected_run_ids": affected_run_ids,
                "affected_operations": tuple(
                    {
                        "run_id": run_id,
                        "operation_id": operation_id,
                        "device_id": device_id,
                        "dispatch_epoch": epoch,
                    }
                    for run_id, operation_id, device_id, epoch in affected_operations
                ),
            }
        )
        return route


def locate_anomaly(runtime: AgentRuntime, report: AnomalyReport) -> AnomalyLocation:
    """Use only local control metadata so hard cutoff never waits for storage."""
    if report.device_owned_hold:
        # Containment still fences the current user. Closing that Run cannot retire a device hold.
        return AnomalyLocation(None, None)
    previous = runtime._control.incoming.read_anomaly_metadata(report.anomaly_id)
    owner = (
        runtime._control.devices.device_snapshot(report.affected_device_ids[0])
        if report.run_id is None
        and report.origin == "device"
        and report.action_id is None
        and report.operation_id is None
        else None
    )
    run_id: str | None
    if previous is not None and previous.run_id is not None:
        run_id = previous.run_id
    elif report.run_id is not None:
        run_id = report.run_id
    else:
        run_id = owner.run_id if owner is not None else None
    local = runtime._control.find_snapshot(run_id) if run_id is not None else None
    root: str | None
    if local is not None:
        root = local.root_run_id
    elif run_id is not None:
        from lagrange_os.runtime.runs.state._recovery_reads import find_live_root

        root = find_live_root(runtime._state_port, run_id)
    else:
        root = None
    return AnomalyLocation(run_id, root, owner)
