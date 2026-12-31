"""Run-scoped device cleanup shared by terminal lifecycle paths."""

from __future__ import annotations

from typing import Mapping

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.payloads import error_payload
from lagrange_os.harness.devices.interfaces import RuntimeDeviceBridge
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics


def close_run_devices(
    bridge: RuntimeDeviceBridge | None,
    *,
    diagnostics: RuntimeDiagnostics,
    run_id: str,
) -> Mapping[str, StructuredError | None]:
    """Close root-owned executors and retain each device's cleanup result."""

    if bridge is None:
        return {}
    results = bridge.close()
    for error in results.values():
        if error is not None:
            diagnostics.emit(
                run_id,
                "device_cleanup_failed",
                {"error": error_payload(error)},
            )
    return results


def device_cleanup_error(
    results: Mapping[str, StructuredError | None],
) -> StructuredError | None:
    """Aggregate failed per-device close results for the terminal Run result."""

    errors = tuple(error for error in results.values() if error is not None)
    if not errors:
        return None
    return StructuredError(
        code="device.cleanup_failed",
        message="One or more Run-scoped devices failed to close.",
        source="harness",
        details={"errors": tuple(error_payload(error) for error in errors)},
    )
