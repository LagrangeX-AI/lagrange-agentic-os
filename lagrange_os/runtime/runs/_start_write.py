"""Atomic registration acknowledgements and actual construction publications."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.ids import new_global_id
from lagrange_os.extensions.contracts import ExtensionSnapshot
from lagrange_os.harness.session.facts import RunChanges, SetExtensionSnapshot
from lagrange_os.harness.session.reporting import LifecycleRecord
from lagrange_os.harness.session.transitions import apply_run_changes
from lagrange_os.runtime.contracts.execution import (
    ChildRunRegistrationResult,
    RunRegistrationResult,
    validate_registration_receipt,
)
from lagrange_os.runtime.contracts.run_binding import RunBinding
from lagrange_os.runtime.runs.state.originals import mutation_originals, registration_request
from lagrange_os.runtime.storage import contracts as storage
from lagrange_os.runtime.storage.budgets import registration_update

if TYPE_CHECKING:
    from lagrange_os.runtime.runs.state.port import RunStatePortImpl


def read_binding(
    port: RunStatePortImpl, run_id: str, *, deadline: Deadline | None = None
) -> RunBinding | None:
    value = port._read(None, storage.ReadBinding(run_id), deadline=deadline).value
    if value is not None and not isinstance(value, RunBinding):
        raise TypeError("Storage returned an invalid Run binding.")
    return value


def registration_progress(
    port: RunStatePortImpl, run_id: str, *, deadline: Deadline | None = None
) -> storage.HandoffProgress:
    """Read the sole original registration receiver's independently versioned progress."""
    reference = storage.OriginalRef("registration-request", 1, run_id)
    deadline = deadline or Deadline(port._call_timeout_s)
    original = port._read(run_id, storage.ReadOriginal(reference), deadline=deadline).value
    if not isinstance(original, storage.OriginalRecord) or len(original.receivers) != 1:
        raise ValueError("Original registration requires exactly one receiver.")
    progress = port._read(
        run_id, storage.ReadHandoff(reference, original.receivers[0]), deadline=deadline
    ).value
    if not isinstance(progress, storage.HandoffProgress):
        raise ValueError("Original registration receiver has no progress.")
    return progress


def claim_registration_attempt(
    port: RunStatePortImpl, claim: storage.HandoffUpdate, *, deadline: Deadline | None = None
) -> storage.HandoffProgress:
    """Save the exact RPC claim before calling its receiver, retaining unknown original I/O."""
    run_id = claim.reference.run_id
    if run_id is None or claim.reference != storage.OriginalRef("registration-request", 1, run_id):
        raise ValueError("Registration claim requires its original Run request.")
    if not port._writer.owns(run_id):
        return port._writer.call(
            run_id, partial(claim_registration_attempt, port, claim, deadline=deadline)
        )
    deadline = deadline or Deadline(port._call_timeout_s)
    revision = port.read_facts(run_id, deadline=deadline).revision
    request = storage.StorageCommit(
        new_global_id("run_registration_attempt"),
        port._scope(run_id),
        (storage.ExpectedRevision(run_id, revision),),
        handoffs=(claim,),
    )
    receipt = port._commit_queue_write(request, deadline)
    return receipt.handoffs[0]


def confirm_binding(
    port: RunStatePortImpl,
    result: RunRegistrationResult | ChildRunRegistrationResult,
    progress: storage.HandoffProgress | None,
) -> storage.StorageReceipt:
    """Save the exact final external reply and, only if confirmed, its immutable binding."""
    run_id = result.run_id
    registration = port.read_registration(run_id)
    validate_registration_receipt(registration_request(registration), result)
    if progress is None:
        progress = registration_progress(port, run_id)
    if progress.reference != storage.OriginalRef("registration-request", 1, run_id):
        raise ValueError("Registration progress belongs to another original.")
    update = registration_update(progress, result)
    facts = port.read_facts(run_id)
    bindings: tuple[RunBinding, ...] = ()
    if result.status == "confirmed":
        parent = registration.header.parent_run_id
        parent_binding = read_binding(port, parent) if parent is not None else None
        if parent is not None and parent_binding is None:
            raise ValueError("Child binding requires the confirmed original parent binding.")
        root = parent_binding.root_run_id if parent_binding is not None else run_id
        bindings = (RunBinding(run_id, root, result.external_run_id),)
    commit = storage.StorageCommit(
        new_global_id("run_commit"),
        port._scope(run_id),
        (storage.ExpectedRevision(run_id, facts.revision),),
        originals=(
            storage.OriginalRecord(storage.OriginalRef("registration-reply", 1, run_id), result),
        ),
        bindings=bindings,
        handoffs=(update,),
    )
    return port._commit_queue_write(commit, Deadline(port._call_timeout_s))


def publish_activation(
    port: RunStatePortImpl, snapshot: ExtensionSnapshot, *, occurred_at: str
) -> None:
    """Persist the actual returned factory snapshot with its one-time Header association."""
    run_id = snapshot.run_id
    facts = port.read_facts(run_id)
    changes, mutation = apply_run_changes(
        facts, RunChanges((SetExtensionSnapshot(snapshot.snapshot_id),), occurred_at)
    )
    registration = port.read_registration(run_id)
    spec = port.read_run_spec(run_id)
    accepted = LifecycleRecord(
        f"{run_id}:accepted",
        port._runtime_instance_id,
        run_id,
        "accepted",
        facts.revision + 2,
        occurred_at,
        {
            "adopted_inputs": dict(spec.inputs),
            "os_run_id": run_id,
            "parent_run_id": registration.header.parent_run_id,
        },
    )
    originals = mutation_originals(
        port._runtime_instance_id, facts, changes, mutation, occurred_at, port._record_receivers
    )
    commit = storage.StorageCommit(
        new_global_id("run_commit"),
        port._scope(run_id),
        (storage.ExpectedRevision(run_id, facts.revision),),
        run_writes=(storage.RunWrite(run_id, changes, snapshot),),
        originals=(
            *originals,
            storage.OriginalRecord(storage.OriginalRef("activation", 1, run_id), snapshot),
            storage.OriginalRecord(
                storage.OriginalRef(accepted.record_id, 1, run_id),
                accepted,
                port._record_receivers,
            ),
        ),
    )
    deadline = Deadline(port._call_timeout_s)
    port._commit_queue_write(port._budget_originals(commit, occurred_at, deadline), deadline)
