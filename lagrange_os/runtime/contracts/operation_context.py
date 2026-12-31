"""Public ownership snapshots read directly from canonical Operation and admission facts."""

from dataclasses import dataclass

from lagrange_os.harness.operations.contracts import OperationRecord


@dataclass(frozen=True)
class OperationContext:
    """One original dispatch identity and its latest authoritative outcome.

    Generation is the admitted DecisionGroup's generation, never the current
    root generation. No Trace, sampled span or device callback creates this view.
    """

    record: OperationRecord
    root_run_id: str
    action_id: str | None
    control_generation: int | None
