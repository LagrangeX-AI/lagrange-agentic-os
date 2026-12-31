"""Derive bounded commit summaries from related replacements and maintained index counts."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.harness.session.facts import RunFactChanges, RunFactSlice, RunHeader
from lagrange_os.harness.session.planning import responsibility_identity
from lagrange_os.harness.session.state_port import RunControlSnapshot, RunMutationResult


def mutation_result(
    facts: RunFactSlice, changes: RunFactChanges, read_ids: set[str]
) -> RunMutationResult:
    """Describe a prospective commit; the caller publishes only after storage confirmation."""
    changed = bool(
        changes.header
        or changes.result_changed
        or changes.operations
        or changes.groups
        or changes.proposals
    )
    operations = {record.ref.operation_id: record for record in changes.operations}
    revision = facts.revision + int(changed)
    return RunMutationResult(
        facts.header.run_id,
        facts.revision,
        revision,
        changed,
        facts.control,
        _control(facts, changes, revision),
        tuple((facts.operations[key], value) for key, value in operations.items()),
        tuple((facts.groups[group.group_id], group) for group in changes.groups),
        tuple((facts.proposals[record.iteration_id], record) for record in changes.proposals),
        {key: operations.get(key) or facts.operations[key] for key in read_ids},
    )


def _operation_counts(
    facts: RunFactSlice, operations: Mapping[str, OperationRecord]
) -> tuple[int, int]:
    pending = facts.control.pending_operation_count
    delta: Counter[tuple[str | int, ...]] = Counter()
    for key, after in operations.items():
        before = facts.operations[key]
        pending += int(after.ref.status == "pending") - int(
            before is not None and before.ref.status == "pending"
        )
        for record, sign in ((before, -1), (after, 1)):
            identity = responsibility_identity(record) if record is not None else None
            if identity is not None:
                delta[identity] += sign
    inflight = facts.control.inflight_operation_count
    for identity, change in delta.items():
        if change:
            count = facts.responsibility_counts[identity]
            if count + change < 0:
                raise ValueError("Inconsistent responsibility read set.")
            inflight += int(count + change > 0) - int(count > 0)
    return pending, inflight


def _approval_count(
    facts: RunFactSlice, header: RunHeader, operations: Mapping[str, OperationRecord]
) -> int:
    if header.guardrail_review_escalations != facts.header.guardrail_review_escalations:
        return sum(
            (record := operations.get(item.operation_id) or facts.operations[item.operation_id])
            is not None
            and record.ref.status == "pending"
            for item in header.guardrail_review_escalations
        )
    approval_ids = {item.operation_id for item in header.guardrail_review_escalations}
    count = facts.control.pending_approval_count
    for key, record in operations.items():
        if key in approval_ids:
            old = facts.operations[key]
            count += int(record.ref.status == "pending") - int(
                old is not None and old.ref.status == "pending"
            )
    return count


def _proposal_summary(
    facts: RunFactSlice, changes: RunFactChanges, revision: int
) -> tuple[int, bool, bool, bool]:
    if not changes.proposals and revision == facts.header.planning_input_revision:
        return (
            facts.control.proposal_count,
            facts.control.latest_proposal_rejected,
            facts.control.latest_proposal_control_invalidated,
            facts.control.latest_signal_duplicate,
        )
    count = facts.proposal_counts[revision]
    latest = facts.latest_proposals[revision]
    for proposal in changes.proposals:
        if proposal.input_revision != revision:
            continue
        if facts.proposals[proposal.iteration_id] is None:
            count += 1
            latest = proposal
        elif latest is not None and latest.iteration_id == proposal.iteration_id:
            latest = proposal
    return (
        count,
        latest is not None and latest.status == "rejected",
        latest is not None and latest.requires_recomputation,
        latest is not None and latest.repeats_signal,
    )


def _required_capacity(facts: RunFactSlice, changes: RunFactChanges) -> int:
    if not changes.groups:
        return facts.control.approval_required_capacity
    new = [group for group in changes.groups if facts.groups[group.group_id] is None]
    if new:
        latest = new[-1]
    else:
        key = facts.latest_group_id
        groups = {group.group_id: group for group in changes.groups}
        if key is None or key not in groups:
            return facts.control.approval_required_capacity
        latest = groups[key]
    return (
        sum(
            decision.kind not in {"finish", "query_operation", "cancel_operation"}
            for decision in latest.effective_decisions
        )
        if latest
        else 0
    )


def _control(facts: RunFactSlice, changes: RunFactChanges, revision: int) -> RunControlSnapshot:
    header = changes.header or facts.header
    operations = {record.ref.operation_id: record for record in changes.operations}
    pending, inflight = _operation_counts(facts, operations)
    count, rejected, invalidated, duplicate = _proposal_summary(
        facts, changes, header.planning_input_revision
    )
    return replace(
        facts.control,
        status=header.status,
        iteration_index=header.iteration_index,
        extension_snapshot_id=header.extension_snapshot_id,
        state_revision=revision,
        planning_input_revision=header.planning_input_revision,
        planning_consumed_revision=header.planning_consumed_revision,
        planning_non_result_revision=header.planning_non_result_revision,
        pending_operation_count=pending,
        inflight_operation_count=inflight,
        has_escalations=bool(header.guardrail_review_escalations),
        pending_approval_count=_approval_count(facts, header, operations),
        approval_required_capacity=_required_capacity(facts, changes),
        proposal_count=count,
        latest_proposal_rejected=rejected,
        latest_signal_duplicate=duplicate,
        latest_proposal_control_invalidated=invalidated,
        uncalled_proposal_count=facts.control.uncalled_proposal_count
        + sum(
            int(proposal.call_was_skipped)
            - int(
                (previous := facts.proposals[proposal.iteration_id]) is not None
                and previous.call_was_skipped
            )
            for proposal in changes.proposals
        ),
        wake_reservation=header.wake_reservation,
        control_calls=header.control_calls,
        has_active_wait=header.mailbox.active_wait is not None,
        loop_feedback_revision=header.loop_feedback_revision,
        confirmed_finish_iteration_id=header.confirmed_finish_iteration_id,
    )
