"""Stable runtime errors for contract and activation failures."""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock
from typing import TYPE_CHECKING

from lagrange_os.common.errors import RuntimeContractError as RuntimeContractError
from lagrange_os.harness.devices.contracts import DeviceGrantDenied as DeviceGrantDenied

if TYPE_CHECKING:
    from lagrange_os.common.errors import StructuredError
    from lagrange_os.extensions.contracts import RuntimeExtensionSnapshot
    from lagrange_os.runtime.contracts.close_report import RuntimeCloseReport


class RunStartNotAdmitted(RuntimeContractError):
    """The submitted root Start was rejected before its original registration."""


class RootSlotOccupied(RunStartNotAdmitted):
    """An earlier root still owns the slot and the submitted original was not registered."""

    def __init__(
        self, subscribe_release: Callable[[Callable[[], None]], Callable[[], None]]
    ) -> None:
        super().__init__(
            "runtime.run.active_root_conflict",
            "A root still owns execution or cleanup responsibility.",
        )
        self._subscribe_release = subscribe_release

    def subscribe_release(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Subscribe once to the blocker leaving the slot, and return cancellation.

        A prior release wakes immediately. Callbacks run outside Control locks
        and only wake the caller. Cancellation detaches still-retained observers.
        """
        if not callable(callback):
            raise TypeError("Root slot release callback must be callable.")
        return self._subscribe_release(callback)


class RuntimeCreationError(RuntimeContractError):
    """Core creation failed before any device could be constructed.

    Creation fails as a whole only when the shared Runtime core cannot be
    established. The caller must be able to settle the attempt without reading
    Runtime internals, so the already generated instance identity, the
    structured cause and the core cleanup result travel with the error. A
    half-built Runtime object is never returned instead.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        runtime_instance_id: str | None,
        error: StructuredError,
        cleanup_report: RuntimeCloseReport,
        cleanup: Callable[[], RuntimeCloseReport] | None = None,
        cleanup_progress: Callable[[], RuntimeCloseReport | None] | None = None,
        cleanup_subscribe: Callable[[Callable[[], None]], Callable[[], None]] | None = None,
        extension_snapshot: RuntimeExtensionSnapshot | None = None,
    ) -> None:
        super().__init__(code, message)
        self.runtime_instance_id = runtime_instance_id
        self.error = error
        self.extension_snapshot = extension_snapshot
        self.cleanup_report = cleanup_report
        self._cleanup = cleanup if not cleanup_report.complete else None
        self._cleanup_lock = Lock()
        self._cleanup_progress = cleanup_progress
        self._cleanup_subscribe = cleanup_subscribe

    def close_progress(self) -> RuntimeCloseReport | None:
        """Observe the original failed-construction owner without advancing cleanup."""
        if self._cleanup_progress is not None:
            return self._cleanup_progress()
        return self.cleanup_report

    def subscribe_close_progress(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Subscribe to the original cleanup owner, including completion before registration."""
        if self._cleanup_subscribe is not None:
            return self._cleanup_subscribe(callback)
        callback()
        return lambda: None

    def resume_cleanup(self) -> RuntimeCloseReport:
        """Continue the original bounded cleanup and return its current evidence.

        This never reconstructs the Runtime or replaces the original creation
        cause. Cleanup may remain incomplete; only explicitly resumable release
        callbacks can be retried. Completed cleanup drops the retained handle.
        """
        with self._cleanup_lock:
            cleanup = self._cleanup
        if cleanup is None:
            return self.cleanup_report
        report = cleanup()
        with self._cleanup_lock:
            if not self.cleanup_report.complete:
                self.cleanup_report = report
            if self.cleanup_report.complete:
                self._cleanup = None
            return self.cleanup_report


class DeviceBindingError(RuntimeContractError):
    """Binding failure reporting which identity canonical Run state now holds.

    Compensation must settle the identity that was actually committed:
    ``canonical_committed`` is False while the Run still holds the unbound
    identity, so settling the bound one would raise an immutable identity
    conflict instead of releasing the reservation. This lives with the stable
    errors because the raising and compensating sides sit in different Runtime
    packages and must not depend on each other's implementation.
    """

    def __init__(self, code: str, message: str, *, canonical_committed: bool) -> None:
        super().__init__(code, message)
        self.canonical_committed = canonical_committed
