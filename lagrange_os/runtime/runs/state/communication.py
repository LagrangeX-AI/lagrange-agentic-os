"""Prepare sender-local wait/signal facts and arbitrate durable inputs at the recipient."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.evidence_limits import evidence_size
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.serialization import to_json_dict, to_json_value
from lagrange_os.common.time import now_iso
from lagrange_os.harness.loop.payloads import SignalPayload, WaitPayload
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.loop.signals import ActiveWait, RunInput, RunMailbox, SignalReceipt
from lagrange_os.harness.session.facts import (
    CountControlCall,
    PutProposal,
    RunChanges,
    RunFactSlice,
    SetMailbox,
    SetPlanning,
)
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.runs.state.port import RunStatePortImpl


class DeliveryRejected(ValueError):
    """A deterministic routing, identity, wait-correlation or capacity rejection."""


def _next_input(facts: RunFactSlice) -> SetPlanning:
    revision = facts.header.planning_input_revision + 1
    return SetPlanning(input_revision=revision, non_result_revision=revision)


def _matches(wait: ActiveWait, message: RunInput) -> bool:
    return message.kind == "signal" and any(
        item.source == "parent"
        and (item.name, item.work_item, item.round_id)
        == (message.name, message.work_item, message.round_id)
        for item in wait.waiting_for
    )


def _offered_inputs(mailbox: RunMailbox, wait: ActiveWait) -> tuple[RunInput, ...]:
    early = dict(mailbox.early_offers)
    return tuple(
        message
        for message in mailbox.inputs
        if message.kind == "signal"
        and (message.wait_ref or early.get(message.message_id)) == wait.wait_ref
    )


def _offer_early(
    mailbox: RunMailbox, wait: ActiveWait, parent_id: str, candidates: tuple[RunInput, ...]
) -> RunMailbox:
    previous = dict(mailbox.early_offers)
    links = tuple(
        (message.message_id, wait.wait_ref)
        for message in candidates
        if message.wait_ref is None
        and message.sender_run_id == parent_id
        and message.message_id not in previous
        and _matches(wait, message)
    )
    return replace(mailbox, early_offers=(*mailbox.early_offers, *links))


def _receive(mailbox: RunMailbox, messages: tuple[RunInput, ...]) -> RunMailbox:
    existing = {message.message_id for message in mailbox.inputs}
    if any(message.message_id in existing for message in messages):
        raise DeliveryRejected("Receiver already has this ID from another original.")
    # Keep the context and this Run's retained control evidence independently bounded.
    updated = replace(mailbox, inputs=(*mailbox.inputs, *messages))
    business = tuple(item for item in updated.inputs if item.kind != "delivery_rejected")
    consumed = set(updated.consumed)
    pending = tuple(item for item in business if item.message_id not in consumed)
    if len(business) > 256 or evidence_size(to_json_value(pending)) > 65536:
        raise DeliveryRejected("Receiver input capacity exhausted.")
    return updated


def _signal(
    owner: RunStatePortImpl, source: RunFactSlice, record: ProposalRecord, deadline: Deadline
) -> tuple[RunMailbox, tuple[RunInput, ...], bool]:
    spec = record.decisions[0].require_payload(SignalPayload)
    target = source.header.parent_run_id if spec.target == "parent" else spec.target
    if target is None:
        raise DeliveryRejected("A root Run has no parent.")
    if spec.target != "parent" and target == source.header.parent_run_id:
        raise DeliveryRejected("Address the parent by the parent target, not a child Run ID.")
    message = RunInput(
        spec.message_id,
        "signal",
        source.header.run_id,
        target,
        spec.name,
        spec.work_item,
        spec.round_id,
        spec.schema_version,
        spec.payload,
        spec.wait_ref,
    )
    mailbox = source.header.mailbox
    for receipt in mailbox.receipts:
        if receipt.message.message_id == spec.message_id:
            if receipt.message != message:
                raise DeliveryRejected("Signal ID conflicts with its immutable original.")
            return replace(mailbox, active_wait=None), (), False
    if (
        len(mailbox.receipts) >= 256
        or source.header.control_calls >= source.header.controls.max_control_calls
    ):
        raise DeliveryRejected("Run control-call budget exhausted.")
    if target != source.header.parent_run_id:
        registration = owner._read(target, storage.ReadRunRegistration(), deadline=deadline).value
        if (
            not isinstance(registration, storage.RunRegistration)
            or registration.header.parent_run_id != source.header.run_id
        ):
            raise DeliveryRejected("Target is outside the direct Run edge.")
    receipt = SignalReceipt(message, record.action_ids[0])
    return (
        replace(mailbox, active_wait=None, receipts=(*mailbox.receipts, receipt)),
        (message,),
        True,
    )


def _wait(
    source: RunFactSlice, record: ProposalRecord
) -> tuple[RunMailbox, tuple[RunInput, ...], bool]:
    decision = record.decisions[0]
    requirements = decision.require_payload(WaitPayload).waiting_for
    mailbox = source.header.mailbox
    if not requirements:
        return replace(mailbox, active_wait=None), (), False
    assert decision.reason is not None
    old = mailbox.active_wait
    if (
        old
        and old.reason == decision.reason
        and old.waiting_for == requirements
        and not _offered_inputs(mailbox, old)
    ):
        return mailbox, (), False
    wait = ActiveWait(record.action_ids[0], decision.reason, requirements, record.input_revision)
    mailbox = replace(mailbox, active_wait=wait)
    parent_needs = tuple(item for item in requirements if item.source == "parent")
    if not parent_needs:
        return mailbox, (), False
    parent = source.header.parent_run_id
    if parent is None:
        raise DeliveryRejected("A root Run has no parent.")
    applied = set(record.adopted_input_ids)
    pending = tuple(message for message in mailbox.pending if message.message_id not in applied)
    mailbox = _offer_early(mailbox, wait, parent, pending)
    offered = {(msg.name, msg.work_item, msg.round_id) for msg in _offered_inputs(mailbox, wait)}
    missing = []
    for index, item in enumerate(parent_needs):
        if (item.name, item.work_item, item.round_id) in offered:
            continue
        missing.append(
            RunInput(
                f"os:{wait.wait_ref}:{index}",
                "wait_request",
                source.header.run_id,
                parent,
                item.name,
                item.work_item,
                item.round_id,
                "1",
                {"reason": wait.reason, "waiting_for": to_json_dict(item)},
                wait.wait_ref,
            )
        )
    return mailbox, tuple(missing), len(missing) < len(parent_needs)


def receive_input(peer: RunFactSlice, message: RunInput, *, unavailable: bool) -> RunChanges:
    """Apply correlation, capacity and terminal checks against the target's CAS version."""
    if peer.header.run_id != message.target_run_id:
        raise ValueError("Inbox payload belongs to another Run.")
    if unavailable or peer.header.status in TERMINAL_RUN_STATUSES:
        raise DeliveryRejected("Receiver is unavailable for business input.")
    wait = peer.header.mailbox.active_wait
    if (
        message.kind == "signal"
        and message.wait_ref is not None
        and (
            peer.header.parent_run_id != message.sender_run_id
            or wait is None
            or wait.wait_ref != message.wait_ref
            or not _matches(wait, message)
        )
    ):
        raise DeliveryRejected("Reply does not match the active child wait and round.")
    if (
        message.kind == "signal"
        and message.wait_ref is not None
        and any(
            (item.wait_ref, item.name, item.work_item, item.round_id)
            == (message.wait_ref, message.name, message.work_item, message.round_id)
            for item in peer.header.mailbox.inputs
        )
    ):
        raise DeliveryRejected("The referenced wait requirement already has a reply.")
    messages = (message,)
    if message.kind == "delivery_rejected":
        received = replace(peer.header.mailbox, inputs=(*peer.header.mailbox.inputs, message))
    else:
        received = _receive(peer.header.mailbox, messages)
    if message.kind == "signal":
        received = _correlate(peer, received, message)
    return RunChanges((SetMailbox(received), _next_input(peer)), now_iso())


def _correlate(peer: RunFactSlice, received: RunMailbox, message: RunInput) -> RunMailbox:
    messages = (message,)
    wait = received.active_wait
    if (
        wait is None
        or message.kind != "signal"
        or message.sender_run_id != peer.header.parent_run_id
    ):
        return received
    if message.wait_ref is None:
        return _offer_early(received, wait, message.sender_run_id, messages)
    delivered = {(m.name, m.work_item, m.round_id) for m in _offered_inputs(received, wait)}
    if all(
        (need.name, need.work_item, need.round_id) in delivered
        for need in wait.waiting_for
        if need.source == "parent"
    ):
        return replace(received, active_wait=None)
    return received


def prepare_communication(
    owner: RunStatePortImpl,
    source: RunFactSlice,
    changes: RunChanges,
    record: ProposalRecord,
    deadline: Deadline,
) -> tuple[RunChanges, tuple[storage.RunOutboxMessage, ...]]:
    """Validate the sender's proposal and enqueue its immutable messages with the same CAS."""
    kind = record.decisions[0].kind
    previous = source.proposals.get(record.iteration_id)
    if previous is not None and previous.status in {"waited", "accepted"}:
        replay = replace(
            record,
            disposition_revision=previous.disposition_revision,
            signal_receipt_action_id=previous.signal_receipt_action_id,
        )
        if replay != previous:
            raise ValueError("Communication proposal conflicts with its admitted original.")
        # The original admission already applied its plan, wake and input revisions together.
        return RunChanges((), changes.occurred_at), ()
    try:
        local = owner._control.snapshot(source.header.run_id)
        if local.generation != record.control_generation or local.blocked or local.ending_requested:
            raise DeliveryRejected("Sender input authority expired.")
        if kind == "signal":
            mailbox, messages, fund = _signal(owner, source, record, deadline)
        else:
            mailbox, messages, fund = _wait(source, record)
    except DeliveryRejected as error:
        return rejected_admission(changes, record, str(error)), ()
    intents = changes.changes
    if kind == "signal":
        message_id = record.decisions[0].require_payload(SignalPayload).message_id
        receipt = next(item for item in mailbox.receipts if item.message.message_id == message_id)
        intents = tuple(
            PutProposal(replace(record, signal_receipt_action_id=receipt.action_id))
            if isinstance(change, PutProposal) and change.record == record
            else change
            for change in intents
        )
    if mailbox != source.header.mailbox:
        intents += (SetMailbox(mailbox),)
    if fund:
        intents += (_next_input(source),)
        if kind == "signal":
            intents += (CountControlCall(),)
    return RunChanges(intents, changes.occurred_at), tuple(
        outgoing_input(message) for message in messages
    )


def outgoing_input(message: RunInput) -> storage.RunOutboxMessage:
    """Namespace the app's immutable signal identity by its original sender."""
    identity = stable_json_hash({"source": message.sender_run_id, "message_id": message.message_id})
    return storage.RunOutboxMessage(
        identity, message.kind, message.sender_run_id, message.target_run_id, to_json_dict(message)
    )


def rejection(message: RunInput, reason: str) -> storage.RunOutboxMessage:
    """Correlate the rejection with the original business input, including its wait round."""
    original = outgoing_input(message).message_id
    reply = replace(
        message,
        kind="delivery_rejected",
        message_id=f"os:rejected:{original}",
        sender_run_id=message.target_run_id,
        target_run_id=message.sender_run_id,
        payload={"message_id": message.message_id, "kind": message.kind, "reason": reason},
    )
    return outgoing_input(reply)


def rejected_admission(changes: RunChanges, record: ProposalRecord, reason: str) -> RunChanges:
    rejected = replace(
        record,
        status="rejected",
        reason_code="invalid_proposal",
        error=runtime_error("runtime.communication.rejected", reason),
        decisions=(),
        action_ids=(),
        accepted_at=None,
        group_id=None,
        plan_committed=False,
        accepted_plan_update=None,
        wake_after_s=None,
        wake_due_at=None,
        wake_token=None,
    )
    return RunChanges(
        (
            SetPlanning(consumed_revision=record.input_revision),
            PutProposal(rejected),
        ),
        changes.occurred_at,
    )
