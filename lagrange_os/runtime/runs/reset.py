"""Revoke one original Start and inspect its canonical lineage without restoring execution."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from lagrange_os.common.deadline import Deadline
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.harness.session.facts import RunFactSlice
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunSpec
from lagrange_os.harness.session.state_port import RunEvidencePending
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.contracts.run_control import RootAdmission, RunResetProgress
from lagrange_os.runtime.runs.cancellation import request_local_cancellation
from lagrange_os.runtime.runs.runtime_state import resolve_runtime_commit, submit_runtime_commit
from lagrange_os.runtime.runs.spawn import retire_revoked_spawns, revisit_spawns
from lagrange_os.runtime.runs.start import _idempotency_identity
from lagrange_os.runtime.runs.state.reads import completed_cleanup
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


@dataclass(frozen=True)
class RunTreeEvidence:
    """One fixed registration index and the complete cleanup proof of every member."""

    root_run_id: str | None
    run_ids: tuple[str, ...]
    revision: int
    fenced: bool
    cleanup_complete: bool


def _invalid(message: str) -> RuntimeContractError:
    return RuntimeContractError("runtime.reset.unconfirmed", message)


def root_admission(runtime: AgentRuntime) -> RootAdmission:
    """Inspect actual local constraints without reserving a slot or publishing a report."""
    root, sealed = runtime._control.root_admission()
    if sealed:
        blocker = "runtime_closed"
    elif root is not None:
        blocker = "root_slot_occupied"
    elif runtime._pending_runtime_commit is not None:
        blocker = "runtime_commit_pending"
    elif runtime.runtime_registration_result.status != "confirmed":
        blocker = "runtime_registration_pending"
    elif not runtime._execution_report_delivery.prepare_business():
        blocker = "report_capacity"
    else:
        blocker = None
    return RootAdmission(blocker is None, root, blocker)


def _original(
    view: storage.StorageView, scope: storage.StorageScope, spec: RunSpec, deadline: Deadline
) -> str | None:
    if not spec.idempotency_key:
        raise _invalid("A root retry identity is required.")
    original = view.read(
        scope,
        storage.ReadRootByIdempotencyKey(spec.idempotency_key),
        timeout_s=deadline.remaining(),
    ).value
    if original is None:
        return None
    if (
        not isinstance(original, storage.RunRegistration)
        or original.header.parent_run_id is not None
        or original.spec != spec
    ):
        raise _invalid("The stored original does not match this root.")
    return original.header.run_id


def _stable_lineage(
    view: storage.StorageView, runtime_id: str, root_id: str, deadline: Deadline
) -> tuple[tuple[str, ...], bool]:
    # Cleanup can advance a member between ReadRunFacts and ReadChildren.
    # Discard every partial page and share the original deadline with one fresh read.
    for _ in range(2):
        try:
            return _lineage(view, runtime_id, root_id, deadline)
        except storage.StorageError as error:
            if error.code != "revision_conflict":
                raise
    raise RunEvidencePending("Run lineage changed during cleanup.")


def _lineage(
    view: storage.StorageView, runtime_id: str, root_id: str, deadline: Deadline
) -> tuple[tuple[str, ...], bool]:
    remaining: deque[tuple[str, str | None]] = deque([(root_id, None)])
    found: set[str] = set()
    complete = True
    while remaining:
        run_id, parent = remaining.popleft()
        if run_id in found:
            raise _invalid("Duplicate or cyclic execution membership.")
        found.add(run_id)
        scope = storage.StorageScope(runtime_id, run_id)
        row = view.read(scope, storage.ReadRunFacts(), timeout_s=deadline.remaining())
        facts = row.value
        if (
            not isinstance(facts, RunFactSlice)
            or row.revision is None
            or (facts.header.run_id, facts.header.parent_run_id) != (run_id, parent)
        ):
            raise _invalid("Missing or conflicting original lineage.")
        complete = (
            complete
            and facts.header.status in TERMINAL_RUN_STATUSES
            and completed_cleanup(facts.header.metadata.get("cleanup"))
        )
        cursor = None
        while True:
            page = view.read(
                scope,
                storage.ReadChildren(after=cursor, expected_revision=row.revision),
                timeout_s=deadline.remaining(),
            ).value
            if not isinstance(page, storage.StoragePage) or page.revision != row.revision:
                raise _invalid("Registration lineage changed during the read.")
            for child in page.items:
                if not isinstance(child, str):
                    raise _invalid("Invalid child identity.")
                remaining.append((child, run_id))
            if page.next_cursor is None:
                break
            if not page.items or page.next_cursor == cursor:
                raise _invalid("Child page did not advance.")
            cursor = page.next_cursor
    return tuple(sorted(found)), complete


def read_run_tree(
    view: storage.StorageView,
    runtime_instance_id: str,
    spec: RunSpec,
    *,
    execution_generation: int,
    timeout_s: float,
) -> RunTreeEvidence:
    """Read an existing scoped view only. An absent root without its fence proves nothing."""
    deadline = Deadline(timeout_s)
    scope = storage.StorageScope(runtime_instance_id)
    row = view.read(scope, storage.ReadRuntime(), timeout_s=deadline.remaining())
    if (
        not isinstance(row.value, storage.RuntimeFacts)
        or row.revision is None
        or not spec.idempotency_key
    ):
        raise _invalid("Missing original Runtime facts or retry key.")
    root_id = _original(view, scope, spec, deadline)
    revoked = row.value.revoked_starts.get(spec.idempotency_key)
    if revoked is not None and (
        not isinstance(revoked, Mapping)
        or revoked["digest"] != _idempotency_identity(spec)
        or revoked["execution_generation"] != execution_generation
        or revoked["root_run_id"] != root_id
    ):
        raise _invalid("Original execution differs from the persistent fence.")
    members, complete = (
        _stable_lineage(view, runtime_instance_id, root_id, deadline)
        if root_id
        else ((), revoked is not None)
    )
    if (
        view.read(scope, storage.ReadRuntime(), timeout_s=deadline.remaining()).revision
        != row.revision
    ):
        raise _invalid("Registration index changed. Re-read the original tree.")
    return RunTreeEvidence(root_id, members, row.revision, revoked is not None, complete)


def _persist(
    runtime: AgentRuntime, spec: RunSpec, reset_id: str, generation: int, deadline: Deadline
) -> None:
    assert spec.idempotency_key
    scope = storage.StorageScope(runtime.runtime_instance_id)
    if runtime._pending_runtime_commit is not None and not resolve_runtime_commit(
        runtime, deadline=deadline
    ):
        raise _invalid("Original Runtime write remains unconfirmed.")
    row = runtime._state_port._read(None, storage.ReadRuntime(), deadline=deadline)
    if not isinstance(row.value, storage.RuntimeFacts) or row.revision is None:
        raise _invalid("Runtime registration is missing.")
    if spec.idempotency_key in row.value.revoked_starts:
        return
    with runtime._state_port._query_use(None):
        root_id = _original(runtime._storage, scope, spec, deadline)
    entry = {
        "digest": _idempotency_identity(spec),
        "root_run_id": root_id,
        "reset_id": reset_id,
        "execution_generation": generation,
    }
    revoked = {**row.value.revoked_starts, spec.idempotency_key: entry}
    request = storage.StorageCommit(
        "revoke:"
        + stable_json_hash(
            {
                "runtime": runtime.runtime_instance_id,
                "entry": entry,
                "key": spec.idempotency_key,
                "revision": row.revision,
            }
        ),
        scope,
        (storage.ExpectedRevision(None, row.revision),),
        runtime_facts=replace(row.value, revoked_starts=revoked),
    )
    submit_runtime_commit(runtime, request, deadline=deadline)


def revoke_run(
    runtime: AgentRuntime,
    spec: RunSpec,
    *,
    reset_id: str,
    reason: str,
    execution_generation: int,
    timeout_s: float,
) -> RunResetProgress:
    """Fence the original intake under Control before storage I/O or normal cancellation."""
    if (
        not reset_id.strip()
        or not reason.strip()
        or type(execution_generation) is not int
        or execution_generation < 1
        or not spec.idempotency_key
        or not runtime.scene_scope.matches(spec.scene_id, spec.scene_epoch)
        or spec.profile != runtime.scene_profile_name
    ):
        raise _invalid("A scoped original Start, generation and reset identity are required.")
    deadline = Deadline(timeout_s)
    try:
        active, reserved, cancel = runtime._control.revoke_start(
            spec.idempotency_key, _idempotency_identity(spec), execution_generation, reason
        )
    except (ValueError, RuntimeError) as error:
        raise _invalid(str(error)) from error
    if active is not None and cancel:
        request_local_cancellation(runtime, active, reason)
    _persist(runtime, spec, reset_id, execution_generation, deadline)
    with runtime._state_port._query_use(None):
        evidence = read_run_tree(
            runtime._storage,
            runtime.runtime_instance_id,
            spec,
            execution_generation=execution_generation,
            timeout_s=deadline.remaining(),
        )
    if not evidence.fenced or (
        active is not None and not reserved and active != evidence.root_run_id
    ):
        raise _invalid("Root registration is inconsistent with the local owner.")
    slot, _ = runtime._control.root_admission()
    pending = reserved or revisit_spawns(runtime, evidence.root_run_id)
    local = [
        snapshot
        for key in evidence.run_ids
        if (snapshot := runtime._control.find_snapshot(key)) is not None
    ]
    released = slot is None or slot != (active or evidence.root_run_id)
    # After a restart the sealed tree has no local workers to finish its old cleanup.
    # This reports software exit only. The device owner verifies the original operations.
    retired = runtime._restored and active is None and not local
    if retired:
        port = runtime._state_port
        registered = frozenset(evidence.run_ids)
        for parent in evidence.run_ids:
            port._writer.submit(
                parent, partial(retire_revoked_spawns, port, parent, registered, deadline)
            ).result(timeout=deadline.remaining())
    exited = (
        released
        and not pending
        and all(snapshot.cleanup_settled for snapshot in local)
        and (evidence.cleanup_complete or retired)
    )
    return RunResetProgress(
        runtime.runtime_instance_id,
        evidence.root_run_id,
        execution_generation,
        evidence.revision,
        evidence.run_ids,
        reserved,
        evidence.root_run_id is None and not reserved,
        exited,
        released,
        slot,
    )
