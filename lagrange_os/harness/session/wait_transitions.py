"""Pure observational wait reduction over original proposals and admitted facts."""

from collections.abc import Mapping
from dataclasses import replace

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import from_json_dict, to_json_dict
from lagrange_os.harness.loop.payloads import WaitPayload
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.loop.signals import RunInput, RunMailbox
from lagrange_os.harness.operations.contracts import OperationRecord, OperationRef
from lagrange_os.harness.session.decision_groups import operation_control_action_id
from lagrange_os.harness.session.planning import operation_planning_fact
from lagrange_os.harness.session.waiting import RunWaitInterval, WaitExitReason


class RunWaitReduction:
    """Collect at most an old exit and a new interval in one finite Run mutation."""

    def __init__(self, waiting: RunWaitInterval | None, occurred_at: str) -> None:
        self.waiting = waiting
        self._occurred_at = occurred_at
        self._updates: dict[str, RunWaitInterval] = {}

    @property
    def updates(self) -> tuple[RunWaitInterval, ...]:
        """Return immutable replacements to append as one original execution report."""
        return tuple(self._updates.values())

    def admit(
        self, previous: ProposalRecord | None, record: ProposalRecord, mailbox: RunMailbox
    ) -> None:
        """Observe first actual admission; rejected or replayed proposals confer no interval."""
        if (
            record.status not in {"accepted", "waited"}
            or not record.decisions
            or (previous is not None and previous.status != "planning")
        ):
            return
        decision = record.decisions[0]
        if decision.kind != "wait":
            self.end("non_wait")
            return
        targets = _original_targets(record)
        current = self.waiting
        new_round = (
            mailbox.active_wait is not None and mailbox.active_wait.wait_ref == record.action_ids[0]
        )
        if (
            current is not None
            and current.ended_at is None
            and current.reason == decision.reason
            and _scope_identity(current.targets) == _scope_identity(targets)
            and (targets["requirements"] or targets["operation_refs"])
            and not new_round
        ):
            return
        self.end("scope_changed")
        if record.accepted_at is None or decision.reason is None:
            raise ValueError("Observed WAIT requires its original admission time and reason.")
        self._set(
            RunWaitInterval(record.action_ids[0], decision.reason, targets, record.accepted_at)
        )

    def operation(self, before: OperationRecord | None, after: OperationRecord) -> None:
        """End only for new canonical terminal evidence about an original target."""
        current = self.waiting
        if (
            current is None
            or current.ended_at is not None
            or after.ref.status == "pending"
            or (
                before is not None
                and before.ref.status == after.ref.status
                and operation_planning_fact(before) == operation_planning_fact(after)
            )
        ):
            return
        refs = _mappings(current.targets["operation_refs"])
        requirements = _mappings(current.targets["requirements"])
        action_id = operation_control_action_id(after.ref, after.ref.run_id)
        if any(
            (item["run_id"], item["operation_id"]) == (after.ref.run_id, after.ref.operation_id)
            for item in refs
        ) or any(
            item["source"] == "action" and item.get("action_id") == action_id
            for item in requirements
        ):
            self.end("target_unknown" if after.ref.status == "unknown" else "target_terminal")

    def mailbox(self, before: RunMailbox, after: RunMailbox, parent_run_id: str | None) -> None:
        """Observe new relevant signal availability independently of consumption ACKs."""
        current = self.waiting
        if current is None or current.ended_at is not None:
            return
        existing = {message.message_id for message in before.inputs}
        offers = dict(after.early_offers)
        new_offers = set(after.early_offers) - set(before.early_offers)
        offered_ids = {identity for identity, _ in new_offers}
        for message in after.inputs:
            if (
                message.message_id not in existing or message.message_id in offered_ids
            ) and _relevant_signal(current, message, parent_run_id, before, after, offers):
                self.end("input_received")
                return

    def end(self, reason: WaitExitReason) -> None:
        """Seal the current observation without asserting provider outcome or physical stop."""
        if self.waiting is not None and self.waiting.ended_at is None:
            self._set(
                replace(
                    self.waiting,
                    ended_at=max(self.waiting.started_at, self._occurred_at),
                    exit_reason=reason,
                )
            )

    def _set(self, waiting: RunWaitInterval) -> None:
        self._updates[waiting.wait_ref] = waiting
        if len(self._updates) > 2:
            raise ValueError("One Run mutation can change at most two wait intervals.")
        self.waiting = waiting


def _original_targets(record: ProposalRecord) -> Mapping[str, object]:
    actual = record.actual_input or {}
    pending = actual.get("pending_operations", ())
    if not isinstance(pending, (tuple, list)):
        raise ValueError("Original pending operations must be a sequence.")
    operations = []
    for item in pending:
        if not isinstance(item, Mapping):
            raise TypeError("Original pending operation must be an OperationRef.")
        ref = from_json_dict(item, OperationRef)
        if ref.run_id != actual.get("run_id") or ref.status != "pending":
            raise ValueError("Wait targets must belong to their original pending context.")
        operations.append(_operation_target(ref))
    requirements = record.decisions[0].require_payload(WaitPayload).waiting_for
    return {
        "schema": "os.wait-targets/v1",
        "requirements": sorted(
            (
                {name: value for name, value in to_json_dict(item).items() if value is not None}
                for item in requirements
            ),
            key=stable_json_hash,
        ),
        "operation_refs": sorted(
            operations, key=lambda item: (item["run_id"], item["operation_id"])
        ),
    }


def _operation_target(ref: OperationRef) -> dict[str, object]:
    target: dict[str, object] = {
        "run_id": ref.run_id,
        "operation_id": ref.operation_id,
        "kind": ref.kind,
        "operation_name": ref.operation_name,
        "target_id": ref.target_id,
    }
    if ref.device_id is not None:
        target.update(device_id=ref.device_id, dispatch_epoch=ref.dispatch_epoch)
    return target


def _scope_identity(targets: Mapping[str, object]) -> str:
    return stable_json_hash(
        {
            "requirements": targets["requirements"],
            "operation_refs": [
                {
                    name: value
                    for name, value in item.items()
                    if name not in {"device_id", "dispatch_epoch"}
                }
                for item in _mappings(targets["operation_refs"])
            ],
        }
    )


def _mappings(value: object) -> tuple[Mapping[str, object], ...]:
    if not isinstance(value, (tuple, list)) or any(not isinstance(item, Mapping) for item in value):
        raise TypeError("Wait target collections must contain mappings.")
    return tuple(value)


def _relevant_signal(
    interval: RunWaitInterval,
    message: RunInput,
    parent_run_id: str | None,
    before: RunMailbox,
    after: RunMailbox,
    offers: Mapping[str, str],
) -> bool:
    if message.kind != "signal":
        return False
    requirements = _mappings(interval.targets["requirements"])
    if not requirements:
        return True
    if message.sender_run_id != parent_run_id:
        return False
    correlations = {interval.wait_ref}
    for mailbox in (before, after):
        if mailbox.active_wait is not None:
            correlations.add(mailbox.active_wait.wait_ref)
    return (message.wait_ref or offers.get(message.message_id)) in correlations and any(
        item["source"] == "parent"
        and (item["name"], item["work_item"], item["round_id"])
        == (message.name, message.work_item, message.round_id)
        for item in requirements
    )
