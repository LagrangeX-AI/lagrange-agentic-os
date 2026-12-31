"""Deliver a source-owned original through an existing trusted permission snapshot."""

from opentelemetry.context import Context
from runtime_trace import TraceContext, extract, run_with

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.errors import StructuredError
from lagrange_os.world_state.contracts import ObservationReceiver
from lagrange_os.world_state.observation import (
    Observation,
    ObservationAuthority,
    ObservationReceipt,
)


def deliver_observation(
    observation: Observation,
    *,
    authority: ObservationAuthority,
    receiver: ObservationReceiver,
    timeout_s: float,
) -> ObservationReceipt:
    """Check original permissions and perform at most one bounded receiver call.

    The App supplies a trusted, durably registered authority and the original
    remaining allowance. It owns progress, current authorization and any actual
    call still in flight. This entry creates no execution, worker or retry owner.
    Receiver failures retain an unknown outcome; only its matching durable
    receipt proves handoff. Device callers cannot write OS runtime status.
    """
    deadline = Deadline(timeout_s)
    rejected = authority.check(observation)
    if rejected is not None:
        return rejected
    try:
        source_trace = extract(observation.trace_context)
    except Exception:  # noqa: BLE001 - diagnostic decoding cannot reject the original.
        source_trace = TraceContext(Context())
    try:
        receipt = run_with(
            source_trace,
            receiver.record_observation,
            observation,
            context=authority.context,
            timeout_s=deadline.remaining(),
        )
    except Exception as error:  # noqa: BLE001 - receiver boundary preserves unknown effects.
        return ObservationReceipt(
            observation.event_id,
            "pending",
            StructuredError(
                "world_state.observation.delivery_unknown",
                "Original observation delivery is unresolved.",
                retryable=True,
                details={"exception_type": type(error).__name__},
            ),
        )
    if not isinstance(receipt, ObservationReceipt) or receipt.event_id != observation.event_id:
        return ObservationReceipt(
            observation.event_id,
            "pending",
            StructuredError(
                "world_state.observation.invalid_receipt",
                "Observation receipt does not identify the original item.",
            ),
        )
    return receipt
