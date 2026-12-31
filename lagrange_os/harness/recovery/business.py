"""Restricted business planning while the original physical recovery remains contained."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

from lagrange_os.common.serialization import freeze_json_mapping
from lagrange_os.harness.loop.interfaces import AgentLoopProposal
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.harness.orchestration.sub_agents import DelegateRequest
from lagrange_os.harness.recovery.contracts import RecoveryContext
from lagrange_os.harness.session.decision_groups import DecisionGroup


@dataclass(frozen=True)
class BusinessDiagnosticLane:
    """Canonical diagnostic history bound to an original Operation or uncalled planner."""

    source_run_id: str
    source_operation_id: str | None
    groups: tuple[DecisionGroup, ...]
    source_iteration_id: str | None = None
    source_input_revision: int | None = None
    source_kind: Literal["device_operation", "uncalled_planner", "not_device_operation"] = (
        "device_operation"
    )
    source_action_id: str | None = None


@dataclass(frozen=True)
class BusinessRecoveryProposal:
    """One grant-free diagnostic proposal for an original Operation, never a new device grant."""

    source_run_id: str
    source_operation_id: str
    proposal: AgentLoopProposal


@dataclass(frozen=True)
class BusinessPlannerRecoveryProposal:
    """One grant-free diagnosis of an original planning input that never called next."""

    source_run_id: str
    source_iteration_id: str
    source_input_revision: int
    proposal: AgentLoopProposal


@dataclass(frozen=True)
class BusinessActionRecoveryProposal:
    """One grant-free software diagnosis of a canonical unissued device Action."""

    source_run_id: str
    source_action_id: str
    proposal: AgentLoopProposal


@dataclass(frozen=True)
class BusinessActionSource:
    """Confirmed refusal and original delegation, never a fabricated device Operation."""

    source_run_id: str
    source_action_id: str
    state_revision: int
    group: DecisionGroup
    proposal: ProposalRecord
    delegation: OperationRecord
    delegate: DelegateRequest
    source_kind: Literal["not_device_operation"] = "not_device_operation"


@dataclass(frozen=True)
class BusinessPlannerSource:
    """Persisted uncalled input and its original delegation, never a device Action."""

    source_run_id: str
    source_iteration_id: str
    source_input_revision: int
    state_revision: int
    record: ProposalRecord
    delegation: OperationRecord
    delegate: DelegateRequest
    source_kind: Literal["uncalled_planner"] = "uncalled_planner"


@dataclass(frozen=True)
class BusinessRecoveryContext:
    """Original persisted facts, never physical execution or stop authority.

    Operation refs in ``recovery_context`` identify their actual affected child.
    ``diagnostic_group`` contains the root's latest original diagnostic Action/results.
    ``diagnostic_lanes`` retain each source Operation's canonical diagnostic history.
    No checkpoint, inventory, device refresh or physical cessation is inferred.
    """

    root_run_id: str
    scene_id: str
    scene_epoch: int
    control_generation: int
    state_revision: int
    recovery_context: RecoveryContext
    inputs: Mapping[str, object]
    diagnostic_group: DecisionGroup | None = None
    diagnostic_lanes: tuple[BusinessDiagnosticLane, ...] = ()
    uncalled_planners: tuple[BusinessPlannerSource, ...] = ()
    not_dispatched_actions: tuple[BusinessActionSource, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", freeze_json_mapping(self.inputs))


class BusinessRecoveryLoop(Protocol):
    """Optional root hook that never substitutes for ordinary next.

    Return one read-only Tool, grant-free diagnostic delegate, business guidance,
    or wait. Repeated input may repeat this callback; App business records must
    use idempotent original-root identities and read back unknown writes.
    Responses do not release containment or change original Operation facts.
    """

    def recover(
        self, context: BusinessRecoveryContext
    ) -> (
        BusinessRecoveryProposal
        | BusinessPlannerRecoveryProposal
        | BusinessActionRecoveryProposal
        | AgentLoopProposal
        | None
    ):
        """Propose a diagnostic Action for this exact root/generation/revision."""
        ...
