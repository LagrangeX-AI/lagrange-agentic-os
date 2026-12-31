"""Correlate actual storage replies with the original parent Action, even before a child exists."""

from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.session.state_port import RunMutationResult


def publish_wake_consumption(
    diagnostics: RuntimeDiagnostics | None, mutation: RunMutationResult
) -> None:
    """Report only a confirmed transition of this token, including a resolved lost commit reply."""
    before, after = mutation.before.wake_reservation, mutation.after.wake_reservation
    if diagnostics is None or before is None or after is None or before.delivered:
        return
    if after.token == before.token and after.delivered:
        diagnostics.emit(
            mutation.run_id,
            "wake_delivery",
            {
                "stage": "consumption_committed",
                "wake_token": after.token,
                "wake_due_at": after.due_at,
                "iteration_id": after.iteration_id,
                "commit_id": mutation.commit_id,
            },
        )
