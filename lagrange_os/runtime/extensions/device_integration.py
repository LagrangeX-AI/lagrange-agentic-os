"""Runtime anomaly injection port for explicitly authored Device providers."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from lagrange_os.harness.anomalies.contracts import AnomalyReport

if TYPE_CHECKING:
    from lagrange_os.runtime.anomalies.contracts import AnomalyReportResult

AnomalyReporter = Callable[[AnomalyReport], "AnomalyReportResult"]


@runtime_checkable
class AnomalyAwareDeviceProvider(Protocol):
    """Public injection port for explicitly authored Device providers."""

    def bind_anomaly_reporter(self, reporter: AnomalyReporter) -> None:
        """Bind ingress before create; pending retains the original and confirms no durable ACK."""
        ...


def bind_anomaly_callback(provider: object, callback: AnomalyReporter) -> None:
    """Bind Runtime ingress to an explicitly authored anomaly-aware provider."""
    if isinstance(provider, AnomalyAwareDeviceProvider):
        provider.bind_anomaly_reporter(callback)


__all__ = ["AnomalyAwareDeviceProvider", "AnomalyReporter", "bind_anomaly_callback"]
