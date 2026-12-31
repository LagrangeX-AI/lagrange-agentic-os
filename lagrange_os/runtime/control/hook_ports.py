"""Single-plugin view of RuntimeControl's local checkpoint credentials."""

from __future__ import annotations

from collections.abc import Mapping
from time import monotonic
from typing import Protocol

from lagrange_os.extensions.hooks import (
    BatchReleaseResult,
    HookHoldRef,
    HookTreeStateSnapshot,
    IdleAbortResult,
    ReleaseHoldResult,
    RunInspectionResult,
    SceneConfigPublishResult,
    TreePolicyAdvanceResult,
)
from lagrange_os.runtime.control.hook_clock import reconcile_clock
from lagrange_os.runtime.control.hook_state import HookState


class HookEffects(Protocol):
    """Lock-free owner of dispatch and expiry work assigned by RuntimeControl."""

    @property
    def state(self) -> HookState:
        """Return this Runtime's hook authority."""
        ...

    def after_release(self, root_id: str, run_id: str, result: ReleaseHoldResult) -> None:
        """Schedule the assigned business or cleanup work outside control."""
        ...

    def expire(self, root_id: str) -> None:
        """Submit the unique expired tree to its cleanup owner."""
        ...


class ScopedHookControl:
    """Bound capability object passed only to the selected hook's provider."""

    def __init__(self, host: HookEffects, hook_id: str) -> None:
        self._host = host
        self._id = hook_id

    @property
    def max_hook_freeze_s(self) -> float:
        """Return the trusted upper bound for any requested freeze."""
        return self._host.state.max_freeze_s

    def publish_scene_config_ref(
        self, config_ref_id: str, *, expected_preset_version: int
    ) -> SceneConfigPublishResult:
        """Publish a complete configuration reference using the Scene preset version."""
        return self._host.state.publish(self._id, config_ref_id, expected_preset_version)

    def advance_tree_policy(
        self, root_run_id: str, *, expected_tree_revision: int
    ) -> TreePolicyAdvanceResult:
        """Advance this hook's version and leave the plugin to publish its prepared rules."""
        return self._host.state.advance(self._id, root_run_id, expected_tree_revision)

    def read_tree_state(self, root_run_id: str) -> HookTreeStateSnapshot:
        """Return this hook's current redacted checkpoint authority."""
        return self._host.state.snapshot(self._id, root_run_id)

    def release_hold(
        self, run_id: str, *, hold_token: str, expected_generation: int
    ) -> ReleaseHoldResult:
        """Release one live token and schedule only its original Run."""
        state = self._host.state
        with state.owner._lock:
            result = state.release(self._id, run_id, hold_token, expected_generation)
            root = state.owner._run(run_id).root_id if result.status != "stale_token" else None
        if root is not None:
            self._host.after_release(root, run_id, result)
        return result

    def release_holds_batch(
        self, root_run_id: str, targets: tuple[HookHoldRef, ...], *, expected_tree_revision: int
    ) -> BatchReleaseResult:
        """Perform a single tree CAS and apply each credential in the same critical section."""
        state = self._host.state
        with state.owner._lock:
            tree = state.trees.get(root_run_id)
            if tree is None or tree.revision != expected_tree_revision:
                return BatchReleaseResult("version_conflict", ())
            results = tuple(
                state.release(self._id, ref.run_id, ref.hold_token, ref.control_generation)
                if ref.run_id in tree.run_ids
                else ReleaseHoldResult("stale_token")
                for ref in targets
            )
        for ref, result in zip(targets, results, strict=True):
            self._host.after_release(root_run_id, ref.run_id, result)
        return BatchReleaseResult("released", results)

    def abort_tree_on_idle_timeout(
        self, run_id: str, *, hold_token: str, expected_generation: int
    ) -> IdleAbortResult:
        """Claim timeout cleanup at most once against the original live token."""
        state = self._host.state
        with state.owner._lock:
            if not state.capabilities[self._id].can_abort_tree_on_idle:
                return IdleAbortResult("forbidden")
            found = state.owned(self._id, run_id, hold_token, expected_generation)
            if found is None:
                return IdleAbortResult("stale_token")
            tree, _, hold = found
            due = hold.ref.idle_deadline_monotonic
            if due is None or monotonic() < due:
                return IdleAbortResult("too_early")
            tree.expired = True
            reconcile_clock(state, tree, monotonic())
            tree.changed()
        self._host.expire(tree.root_id)
        return IdleAbortResult("idle_expired")

    def read_run_inspection(
        self, run_id: str, *, hold_token: str, expected_generation: int, include_input: bool = True
    ) -> RunInspectionResult:
        """Read full checkpoint details and original input for a live hold owned by this hook."""
        state = self._host.state
        with state.owner._lock:
            found = state.owned(self._id, run_id, hold_token, expected_generation)
            if found is None:
                return RunInspectionResult("stale_token")
            _, candidate, _ = found
            summary = candidate.summary
            raw: Mapping[str, object] = candidate.raw
        inspection = dict(summary)
        inspection["input"] = raw
        return RunInspectionResult("ok", inspection)
