"""Immutable device ports; Control owns permissions and storage owns facts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from lagrange_os.common.operation_evidence import DeviceCloseEvidence, DeviceStopEvidence
from lagrange_os.device_api.contracts.capabilities import CapabilityRequest
from lagrange_os.device_api.contracts.operation_context import DeviceOperationContext
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
)
from lagrange_os.harness.operations.results import OperationResultReceipt
from lagrange_os.runtime.control import RuntimeControl
from lagrange_os.world_state import ObservationSink, ScopedWorldStateReader


@dataclass(frozen=True)
class _RunDeviceScope:
    """Canonical reads and original evidence ports shared by narrowed Run views.

    No Run membership, Operation projection, permission flag or lock lives here.
    Source revisions are supplied by the fact coordinator after its domain checks.
    """

    control: RuntimeControl
    bind_operation: Callable[[OperationRef], None]
    accept_update: Callable[[OperationStatusUpdate], OperationResultReceipt]
    accept_stop: Callable[
        [OperationRef, DeviceStopEvidence | DeviceCloseEvidence], OperationResultReceipt
    ]
    read_record: Callable[[OperationRef], OperationRecord]
    read_operation: Callable[[str, str], OperationRecord | None]
    source_revisions: Callable[[str], tuple[tuple[str, int], ...]]
    runtime_revision: Callable[[], int]
    physical_guard: Callable[
        [tuple[tuple[str, int], ...], int | None], Callable[[Callable[[], bool]], bool]
    ]
    create_context: Callable[
        [OperationRef, CapabilityRequest, ScopedWorldStateReader, ObservationSink],
        DeviceOperationContext,
    ]
    read_operations_batch: (
        Callable[[str, tuple[str, ...]], Mapping[str, OperationRecord | None]] | None
    ) = None
