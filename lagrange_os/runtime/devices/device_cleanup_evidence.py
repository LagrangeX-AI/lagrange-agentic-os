"""Collect and validate what a physical device adapter proved it finished.

Runtime cannot derive that a driver stopped from the absence of an exception: a
bounded join can return while the worker is still alive, and a method that does
not exist proves nothing. So the adapter states what it observed, and this
module decides what may be believed.

Evidence accrues rather than being judged per call. An adapter can confirm one
duty at a time - reporting first, the connection only once its worker is gone -
and the provider retains the original close across every later finite pass.
"""

from __future__ import annotations

from lagrange_os.common.errors import StructuredError
from lagrange_os.device_api.contracts import DeviceCleanupContext, DeviceCleanupResult
from lagrange_os.runtime.contracts.close_report import DeviceStopResult


def merge_cleanup_evidence(
    current: DeviceCleanupResult, reported: DeviceCleanupResult
) -> DeviceCleanupResult:
    """Combine evidence across cleanup calls; a claim is never withdrawn."""

    previous = current.binding_close
    latest = reported.binding_close or previous
    if previous is not None and latest is not None:
        if (
            previous.binding_id,
            previous.device_id,
            previous.source_generation,
            previous.close_request_id,
        ) != (
            latest.binding_id,
            latest.device_id,
            latest.source_generation,
            latest.close_request_id,
        ):
            raise ValueError("Cleanup belongs to another original binding or Close.")
        if latest.revision < previous.revision:
            return current
        if latest != previous and latest.revision == previous.revision:
            raise ValueError("Conflicting original lifecycle revision.")
        if previous.binding_released and not latest.binding_released:
            raise ValueError("A released binding cannot reopen.")
    return DeviceCleanupResult(
        reporting_stopped=current.reporting_stopped or reported.reporting_stopped,
        callbacks_drained=current.callbacks_drained or reported.callbacks_drained,
        connection_closed=current.connection_closed or reported.connection_closed,
        binding_close=latest,
        control_revoked=current.control_revoked or reported.control_revoked,
        no_physical_effect=current.no_physical_effect or reported.no_physical_effect,
        physical_stop_confirmed=current.physical_stop_confirmed or reported.physical_stop_confirmed,
    )


def validated_cleanup_evidence(returned: object, failures: list[str]) -> DeviceCleanupResult:
    """Accept only a well-formed result; anything else is a contract failure.

    ``DeviceCleanupResult`` rejects non-bool fields at construction, so a
    provider returning a truthy placeholder raises there rather than settling a
    device that never stopped. Missing results violate the explicit contract.
    """

    if isinstance(returned, DeviceCleanupResult):
        return returned
    failures.append("invalid_cleanup_result")
    return DeviceCleanupResult()


def issue_cleanup_stop(
    physical: object,
    context: DeviceCleanupContext,
    failures: list[str],
    *,
    binding_only: bool = False,
) -> DeviceCleanupResult:
    """Advance the original physical cleanup and accept only its explicit evidence.

    Evidence, not the absence of an exception: a bounded join can return while
    the worker is still alive and a missing method proves nothing, so an adapter
    that states nothing stays unconfirmed.
    """

    try:
        close = getattr(physical, "request_binding_close" if binding_only else "close", None)
        if not callable(close):
            failures.append("close")
            return DeviceCleanupResult()
        return validated_cleanup_evidence(close(context), failures)
    except Exception:  # noqa: BLE001 - provider cleanup boundary.
        failures.append("close")
        return DeviceCleanupResult()


def classify_cleanup(
    device_id: str,
    evidence: DeviceCleanupResult,
    *,
    unsafe: bool,
    failures: list[str],
) -> tuple[DeviceStopResult, StructuredError | None]:
    """Decide what the accrued evidence proves about one device.

    ``unknown`` records missing physical evidence independently of local retirement.
    """

    if failures:
        return "failed", StructuredError(
            code="device.close.failed",
            message="Device resource cleanup failed.",
            source="runtime_device_resources",
            details={"device_id": device_id, "failed_steps": tuple(failures)},
        )
    proof = evidence.binding_close or evidence
    if not unsafe and evidence.fully_settled:
        if proof.physical_stop_confirmed and not proof.no_physical_effect:
            return "confirmed", None
        if proof.no_physical_effect and proof.control_revoked and not proof.physical_stop_confirmed:
            return "not_required", None
    return "unknown", StructuredError(
        code="device.close.unconfirmed",
        message="Device adapter did not confirm a physical stop.",
        source="runtime_device_resources",
        details={"device_id": device_id},
    )
