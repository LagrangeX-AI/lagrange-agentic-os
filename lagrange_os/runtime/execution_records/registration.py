"""Runtime containment for authoritative execution reports and device selections."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.errors import StructuredError
from lagrange_os.common.payloads import error_payload
from lagrange_os.harness.devices.contracts import EntitySelectionResult, EntitySelector
from lagrange_os.world_state import WorldStateServiceError


def _service_error(suffix: str, exc: Exception) -> StructuredError:
    return StructuredError(
        code=f"execution_records.service.{suffix}",
        message="Execution record service call failed.",
        source="execution_records",
        details={"exception_type": type(exc).__name__},
    )


def _inactive_run_error() -> StructuredError:
    return StructuredError(
        code="execution.run_terminal",
        message="Device selection is disabled after the local Run becomes terminal.",
        source="runtime",
    )


@dataclass
class RuntimeEntitySelector:
    """Contain externally recorded selections separately from report-only Harness access."""

    service: EntitySelector
    is_write_allowed: Callable[[], bool]
    on_invalidated: Callable[[StructuredError], None] | None = None

    def _writes_allowed(self) -> bool:
        return self.is_write_allowed()

    def _handle_invalidation(self, error: StructuredError | None) -> None:
        if (
            error is not None
            and error.code
            in {
                "execution.fenced",
                "execution.run_ancestor_terminal",
                "execution.run_terminal",
            }
            and self.on_invalidated is not None
        ):
            self.on_invalidated(error)

    def select_entity(
        self,
        *,
        run_id: str,
        device_id: str,
        request_id: str,
        timeout_s: float,
    ) -> EntitySelectionResult:
        """Retry a lost selection acknowledgement once using the original identity.

        The service owns transport timeouts and atomic request deduplication.
        Exhaustion preserves the request identity and unknown selection effect.
        """

        deadline = Deadline(timeout_s)
        for attempt in range(2):
            result = self._select_entity_once(
                run_id=run_id, device_id=device_id, request_id=request_id, deadline=deadline
            )
            if result.error is None:
                return result
            if not result.error.retryable:
                if attempt == 0:
                    return result
                break
        return EntitySelectionResult(
            error=StructuredError(
                code="execution_records.selection.uncertain",
                message="Selection ACK unavailable; the Device may already be selected.",
                source="execution_records",
                details={
                    "run_id": run_id,
                    "device_id": device_id,
                    "request_id": request_id,
                    "cause": error_payload(result.error),
                },
            )
        )

    def _select_entity_once(
        self, *, run_id: str, device_id: str, request_id: str, deadline: Deadline
    ) -> EntitySelectionResult:

        if not self._writes_allowed():
            return EntitySelectionResult(error=_inactive_run_error())
        try:
            result = self.service.select_entity(
                run_id=run_id,
                device_id=device_id,
                request_id=request_id,
                timeout_s=deadline.remaining(),
            )
        except WorldStateServiceError as exc:
            self._handle_invalidation(exc.error)
            return EntitySelectionResult(error=exc.error)
        except Exception as exc:  # noqa: BLE001 - external service boundary.
            return EntitySelectionResult(error=_service_error("entity_selection_failed", exc))
        if not isinstance(result, EntitySelectionResult):
            return EntitySelectionResult(
                error=StructuredError(
                    code="execution_records.service.invalid_response",
                    message="Device selection returned an invalid result.",
                    source="execution_records",
                )
            )
        self._handle_invalidation(result.error)
        return result
