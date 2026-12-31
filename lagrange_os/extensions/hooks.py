"""Process-local execution hook contracts. All run identities here belong to OS."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Literal, Protocol

from lagrange_os.common.serialization import freeze_json_mapping

HookStage = Literal["before_planning", "before_dispatch"]
BudgetMode = Literal["keep_ticking", "freeze_when_tree_paused"]


@dataclass(frozen=True)
class HookCapabilities:
    """Privileges explicitly granted by the trusted Runtime profile."""

    can_freeze_budget: bool = False
    can_abort_tree_on_idle: bool = False
    can_inspect_raw_input: bool = True

    def __post_init__(self) -> None:
        if not all(type(value) is bool for value in vars(self).values()):
            raise ValueError("Hook capabilities require explicit booleans.")


@dataclass(frozen=True)
class HookAction:
    """One governed action's kind and public device or Tool target."""

    kind: str
    target_id: str | None = None


@dataclass(frozen=True)
class HookRequest:
    """Immutable redacted candidate offered for one policy version."""

    run_id: str
    root_run_id: str
    stage: HookStage
    tree_policy_seq: int
    actions: tuple[HookAction, ...] = ()
    error_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProceedDecision:
    """Allow one candidate under the rule version actually evaluated."""

    evaluated_policy_seq: int

    def __post_init__(self) -> None:
        _validate_sequence(self.evaluated_policy_seq)


def _validate_sequence(seq: int) -> None:
    if type(seq) is not int or seq < 0:
        raise ValueError("An evaluated hook policy requires a nonnegative version.")


@dataclass(frozen=True)
class PauseDecision:
    """Request a scoped hold with bounded, explicitly requested clock behavior."""

    evaluated_policy_seq: int
    reason: str
    budget_mode: BudgetMode = "keep_ticking"
    max_freeze_s: float | None = None
    idle_timeout_s: float | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_sequence(self.evaluated_policy_seq)
        if type(self.reason) is not str or not self.reason.strip():
            raise ValueError("A pause requires a nonempty reason.")
        if self.budget_mode not in ("keep_ticking", "freeze_when_tree_paused"):
            raise ValueError("Unknown hook budget mode.")
        if (self.budget_mode == "keep_ticking") != (self.max_freeze_s is None):
            raise ValueError("Only a freeze decision requires max_freeze_s.")
        for bound in (self.max_freeze_s, self.idle_timeout_s):
            if bound is not None and (
                type(bound) not in {int, float} or not isfinite(bound) or bound <= 0
            ):
                raise ValueError("Hook timeouts must be finite and positive.")
        object.__setattr__(self, "metadata", freeze_json_mapping(self.metadata))


HookDecision = ProceedDecision | PauseDecision


@dataclass(frozen=True)
class HookHoldRef:
    """Identify an individual hook's hold within one generation."""

    run_id: str
    hold_token: str
    control_generation: int


@dataclass(frozen=True)
class PauseCheckpointRef(HookHoldRef):
    """Visible details of a checkpoint owned by the reading hook."""

    stage: HookStage
    reason: str
    waiting_for_other_hooks: bool
    budget_mode: BudgetMode
    other_active_hold_count: int = 0
    idle_deadline_monotonic: float | None = None


@dataclass(frozen=True)
class HookTreeStateSnapshot:
    """Ordered, hook-scoped projection of one local Root tree."""

    root_run_id: str
    tree_revision: int
    checkpoint_event_seq: int
    tree_policy_seq: int
    checkpoints: tuple[PauseCheckpointRef, ...]
    run_ids: tuple[str, ...]
    budget_frozen: bool = False
    paused_budget_total_s: float = 0.0
    blocking_inflight_count: int = 0
    can_inspect_raw_input: bool = True
    remaining_duration_s_by_run: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SceneConfigPublishResult:
    """Current preset version and the still-needed references after a successful publication."""

    status: Literal["published", "version_conflict", "closing"]
    preset_version: int
    retained_config_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class TreePolicyAdvanceResult:
    """Tree and policy versions at the policy CAS linearization point."""

    status: Literal["advanced", "version_conflict"]
    tree_revision: int
    tree_policy_seq: int


@dataclass(frozen=True)
class ReleaseHoldResult:
    """Outcome for the original individual hold."""

    status: Literal["released", "released_waiting_others", "stale_token", "idle_expired"]


@dataclass(frozen=True)
class BatchReleaseResult:
    """CAS outcome and individual release results in input order."""

    status: Literal["released", "version_conflict"]
    results: tuple[ReleaseHoldResult, ...]


@dataclass(frozen=True)
class IdleAbortResult:
    """Strict-deadline idle termination decision."""

    status: Literal["idle_expired", "too_early", "stale_token", "forbidden"]


@dataclass(frozen=True)
class RunInspectionResult:
    """Immutable JSON for an authorized, live checkpoint."""

    status: Literal["ok", "stale_token", "forbidden"]
    inspection: Mapping[str, object] = field(default_factory=dict)


class HookControl(Protocol):
    """Control authority scoped to a single selected hook in one Runtime."""

    @property
    def max_hook_freeze_s(self) -> float:
        """Return the trusted upper bound for any requested freeze."""
        ...

    def publish_scene_config_ref(
        self, config_ref_id: str, *, expected_preset_version: int
    ) -> SceneConfigPublishResult:
        """Publish a prepared configuration only at the expected version."""
        ...

    def advance_tree_policy(
        self, root_run_id: str, *, expected_tree_revision: int
    ) -> TreePolicyAdvanceResult:
        """Advance only this hook's policy at the expected tree revision."""
        ...

    def read_tree_state(self, root_run_id: str) -> HookTreeStateSnapshot:
        """Return a redacted projection containing only this hook's tokens."""
        ...

    def release_hold(
        self, run_id: str, *, hold_token: str, expected_generation: int
    ) -> ReleaseHoldResult:
        """Release one live hold before its idle deadline."""
        ...

    def release_holds_batch(
        self, root_run_id: str, targets: tuple[HookHoldRef, ...], *, expected_tree_revision: int
    ) -> BatchReleaseResult:
        """Apply a batch to the expected tree and report each result."""
        ...

    def abort_tree_on_idle_timeout(
        self, run_id: str, *, hold_token: str, expected_generation: int
    ) -> IdleAbortResult:
        """Terminate only on an authorized current hold at or past its deadline."""
        ...

    def read_run_inspection(
        self, run_id: str, *, hold_token: str, expected_generation: int, include_input: bool = True
    ) -> RunInspectionResult:
        """Inspect an owned current hold with full checkpoint details and original input."""
        ...


class Hook(Protocol):
    """Observe lifecycle and vote within the trusted Profile call budget.

    A timed-out start or vote fails its original Run. Tree notification timeouts are
    diagnostic. A provider remains responsible for actually returning after timeout.
    """

    def on_run_started(self, run_id: str, root_run_id: str, latched_config_ref: str | None) -> None:
        """Initialize an admitted Run with its Root reservation's preset."""
        ...

    def propose_before_planning(self, request: HookRequest) -> HookDecision:
        """Evaluate admission before allocating the next model iteration."""
        ...

    def propose_before_dispatch(self, request: HookRequest) -> HookDecision:
        """Evaluate one entire governed group or original control proposal."""
        ...

    def on_checkpoint_installed(self, state: HookTreeStateSnapshot) -> None:
        """Observe the newly installed checkpoint without holding control locks."""
        ...

    def on_tree_state_changed(self, state: HookTreeStateSnapshot) -> None:
        """Observe the latest ordered tree revision."""
        ...

    def on_preempted(self, state: HookTreeStateSnapshot) -> None:
        """Observe revocation of invalidated holds."""
        ...

    def on_run_terminal(self, state: HookTreeStateSnapshot) -> None:
        """Observe retirement of a member of this tree."""
        ...
