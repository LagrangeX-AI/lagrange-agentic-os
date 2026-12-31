"""Decision group lifecycle state shared by Harness session and context."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal, Mapping

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.serialization import assert_json_safe, freeze_json_mapping
from lagrange_os.common.time import next_iso, normalize_iso
from lagrange_os.harness.devices.contracts import RunDeviceView
from lagrange_os.harness.loop.decision import AgentDecision, DecisionKind
from lagrange_os.harness.operations.contracts import OperationRef

DecisionResultStatus = Literal["pending", "succeeded", "failed", "uncertain"]
DecisionGroupStatus = Literal["pending", "succeeded", "partial", "failed"]

_DECISION_RESULT_STATUSES = {"pending", "succeeded", "failed", "uncertain"}
_DECISION_GROUP_STATUSES = {"pending", "succeeded", "partial", "failed"}


def decision_child_id(group_id: str, decision_index: int) -> str:
    """Return the stable identity of one decision inside a group."""

    return f"{group_id}:{decision_index}"


def decision_action_id(group_id: str, decision_index: int) -> str:
    """Return the stable world-action identity derived from one decision."""

    return f"{group_id}:action:{decision_index}"


def operation_control_action_id(operation: OperationRef, run_id: str) -> str | None:
    """Identify the persisted business Action that owns an ordinary control target."""
    if (
        operation.run_id != run_id
        or operation.decision_group_id is None
        or operation.decision_index is None
        or operation.kind == "approval"
        or (operation.kind == "human_task" and operation.operation_name == "effect_verification")
    ):
        return None
    return decision_action_id(operation.decision_group_id, operation.decision_index)


@dataclass(frozen=True)
class DecisionResult:
    """Result of one AgentDecision inside a DecisionGroup lifecycle.

    not_dispatched proves that the external invocation did not enter. A local
    handler may already have claimed its index before rejecting device resolution.
    """

    decision_index: int
    kind: DecisionKind
    status: DecisionResultStatus
    operation: OperationRef | None = None
    result: Mapping[str, object] = field(default_factory=dict)
    progress: Mapping[str, object] = field(default_factory=dict)
    error: StructuredError | None = None
    updated_at: str | None = None
    source_sequence: int = 1
    not_dispatched: bool = False
    finished_at: str | None = None

    def __post_init__(self) -> None:
        if self.not_dispatched and (self.operation is not None or self.status != "failed"):
            raise ValueError("Not-dispatched evidence cannot coexist with an Operation.")
        if type(self.source_sequence) is not int or self.source_sequence < 1:
            raise ValueError("DecisionResult.source_sequence must be positive.")
        if self.decision_index < 0:
            raise ValueError("DecisionResult.decision_index must be non-negative.")
        if self.status not in _DECISION_RESULT_STATUSES:
            raise ValueError(f"Unsupported DecisionResult.status: {self.status}")
        if self.operation is not None and not isinstance(self.operation, OperationRef):
            raise TypeError("DecisionResult.operation must be OperationRef.")
        if self.updated_at is not None:
            _normalize_timestamp(self, "updated_at", "DecisionResult.updated_at")
        if self.finished_at is not None:
            _normalize_timestamp(self, "finished_at", "DecisionResult.finished_at")
        assert_json_safe(self.result)
        assert_json_safe(self.progress)

    @property
    def physical_outcome_unknown(self) -> bool:
        """A dispatched physical operation has no confirmed outcome to report for its Action."""
        return (
            self.kind == "device_action"
            and self.operation is not None
            and self.operation.device_id is not None
            and self.operation.status == "unknown"
        )


@dataclass(frozen=True)
class DecisionGroup:
    """Lifecycle state for one AgentDecision tuple proposed in a loop step.

    Governance approval fixes effective parameters; current dispatch authority
    still belongs to the original control generation and its live owner.
    """

    group_id: str
    decisions: tuple[AgentDecision, ...]
    results: tuple[DecisionResult, ...] = ()
    status: DecisionGroupStatus = "pending"
    created_at: str = field(kw_only=True)
    effective_decisions: tuple[AgentDecision, ...] = ()
    iteration_id: str | None = None
    root_run_id: str | None = None
    control_generation: int | None = None
    action_device_ids: tuple[str | None, ...] | None = None
    dispatch_started: tuple[int, ...] = ()
    dispatch_closed: bool = False
    evaluation: Mapping[str, object] = field(default_factory=dict)
    evaluation_sequence: int = 0
    governance_approved: bool = False

    def __post_init__(self) -> None:
        # Validation order is part of the contract: a group that breaks several
        # rules reports the same one it always has.
        _require_non_empty(self.group_id, "DecisionGroup.group_id")
        _normalize_timestamp(self, "created_at", "DecisionGroup.created_at")
        object.__setattr__(self, "evaluation", freeze_json_mapping(self.evaluation))
        self._validate_proposal()
        self._validate_control_identity()
        self._validate_action_bindings()
        self._normalize_effective_decisions()
        self._normalize_results()
        if (
            type(self.dispatch_closed) is not bool
            or type(self.governance_approved) is not bool
            or any(
                type(index) is not int or not 0 <= index < len(self.decisions)
                for index in self.dispatch_started
            )
            or len(set(self.dispatch_started)) != len(self.dispatch_started)
        ):
            raise ValueError(
                "DecisionGroup dispatch facts require unique indices and boolean approval/cutoff."
            )

    def _validate_proposal(self) -> None:
        """Require a non-empty group of decisions that may actually be executed."""
        if not self.decisions:
            raise ValueError("DecisionGroup.decisions must be non-empty.")
        if any(decision.kind == "wait" for decision in self.decisions):
            raise ValueError("wait cannot create a DecisionGroup.")

    def _validate_control_identity(self) -> None:
        """Require the execution generation this group was admitted under."""
        if (self.root_run_id is None) != (self.control_generation is None):
            raise ValueError("DecisionGroup control identity must be supplied together.")
        if self.control_generation is not None and self.control_generation < 0:
            raise ValueError("DecisionGroup control generation must be non-negative.")
        if self.iteration_id is not None and not self.iteration_id.strip():
            raise ValueError("DecisionGroup iteration identity must be non-empty.")

    def _validate_action_bindings(self) -> None:
        """Require Entity attribution to stay aligned with the decisions."""
        if self.action_device_ids is None:
            return
        if len(self.action_device_ids) != len(self.decisions):
            raise ValueError("DecisionGroup.action_device_ids must align with indexed decisions.")
        if any(
            device_id is not None and (not isinstance(device_id, str) or not device_id.strip())
            for device_id in self.action_device_ids
        ):
            raise ValueError(
                "DecisionGroup.action_device_ids must contain non-empty strings or None."
            )

    def _normalize_effective_decisions(self) -> None:
        """Default the governed decisions to the proposal and keep them index-aligned."""
        effective = self.effective_decisions or self.decisions
        if len(effective) != len(self.decisions) or any(
            proposed.kind != reviewed.kind for proposed, reviewed in zip(self.decisions, effective)
        ):
            raise ValueError("Effective decisions must preserve proposal count and indexed kinds.")
        object.__setattr__(self, "effective_decisions", effective)

    def _normalize_results(self) -> None:
        """Stamp results that arrived without their own update time."""
        if self.status not in _DECISION_GROUP_STATUSES:
            raise ValueError(f"Unsupported DecisionGroup.status: {self.status}")
        normalized_results: list[DecisionResult] = []
        for result in self.results:
            if not isinstance(result, DecisionResult):
                raise TypeError("DecisionGroup.results must contain DecisionResult values.")
            normalized_results.append(
                result
                if result.updated_at is not None
                else replace(result, updated_at=next_iso(self.created_at, current=self.created_at))
            )
        object.__setattr__(self, "results", tuple(normalized_results))

    def is_terminal(self) -> bool:
        """Return whether all decision results have reached a group terminal status."""

        return self.status != "pending"

    def finish_result(self) -> DecisionResult | None:
        """Return the finish result when this group contains a finish decision."""

        return next((result for result in self.results if result.kind == "finish"), None)

    def to_proposed_event_payload(self) -> dict[str, object]:
        """Return the event payload projection for this proposed decision group."""

        if len(self.decisions) == 1:
            payload = self.decisions[0].to_event_payload()
            payload["group_id"] = self.group_id
            payload["child_count"] = 1
            return payload
        return {
            "group_id": self.group_id,
            "child_count": len(self.decisions),
            "children": tuple(
                {
                    **decision.to_event_payload(),
                    "decision_index": index,
                }
                for index, decision in enumerate(self.decisions)
            ),
        }

    def derived_status(self) -> DecisionGroupStatus:
        """Return the lifecycle status implied by current child results."""

        if len(self.results) < len(self.decisions):
            return "pending"
        if any(result.status == "pending" for result in self.results):
            return "pending"
        if all(result.status == "succeeded" for result in self.results):
            return "succeeded"
        if any(result.status == "succeeded" for result in self.results):
            return "partial"
        return "failed"

    def with_result(self, result: DecisionResult, *, occurred_at: str) -> DecisionGroup:
        """Return a group with one result appended or replaced by decision_index."""

        current = next(
            (item for item in self.results if item.decision_index == result.decision_index),
            None,
        )
        normalized = self._normalize_result(result, current=current, occurred_at=occurred_at)
        if normalized == current and self.status == self.derived_status():
            return self
        results = tuple(
            item for item in self.results if item.decision_index != result.decision_index
        )
        return self._with_normalized_results(results + (normalized,))

    def with_replaced_results(
        self,
        results: tuple[DecisionResult, ...],
        *,
        occurred_at: str,
    ) -> DecisionGroup:
        """Return the group with its result set replaced and status derived."""

        current_by_index = {result.decision_index: result for result in self.results}
        normalized = tuple(
            self._normalize_result(
                result,
                current=current_by_index.get(result.decision_index),
                occurred_at=occurred_at,
            )
            for result in results
        )
        return self._with_normalized_results(normalized)

    def _normalize_result(
        self,
        result: DecisionResult,
        *,
        current: DecisionResult | None,
        occurred_at: str,
    ) -> DecisionResult:
        if current is not None and _same_action_content(result, current):
            return replace(
                result,
                updated_at=current.updated_at,
                finished_at=current.finished_at,
                source_sequence=current.source_sequence,
            )
        previous = (
            current.updated_at
            if current is not None and current.updated_at is not None
            else self.created_at
        )
        updated_at = next_iso(previous, current=occurred_at)
        finished_at = current.finished_at if current is not None else None
        previous_unknown = current is not None and current.physical_outcome_unknown
        if previous_unknown:
            finished_at = None
        if (
            finished_at is None
            and result.status != "pending"
            and not result.physical_outcome_unknown
            and (current is None or current.status == "pending" or previous_unknown)
        ):
            finished_at = updated_at
        return replace(
            result,
            updated_at=updated_at,
            finished_at=finished_at,
            source_sequence=current.source_sequence + 1 if current is not None else 1,
        )

    def _with_normalized_results(
        self,
        results: tuple[DecisionResult, ...],
    ) -> DecisionGroup:
        ordered = tuple(sorted(results, key=lambda item: item.decision_index))
        return replace(self, results=ordered).with_derived_status()

    def with_derived_status(self) -> DecisionGroup:
        """Return a group whose status matches its current child results."""

        return replace(self, status=self.derived_status())

    def with_status(self, status: DecisionGroupStatus) -> DecisionGroup:
        """Return a group with updated lifecycle status."""

        return replace(self, status=status)

    def with_action_device_ids(
        self,
        selected_device_ids: Mapping[str, str],
    ) -> DecisionGroup:
        """Bind each Action to its original selected device identity."""

        bound = list(self.action_device_ids or (None,) * len(self.decisions))
        results = {result.decision_index: result for result in self.results}
        for index, decision in enumerate(self.effective_decisions):
            if bound[index] is not None:
                continue
            result = results.get(index)
            device_id = _decision_device_id(decision, result, selected_device_ids)
            if device_id is not None:
                bound[index] = device_id
        return replace(self, action_device_ids=tuple(bound))

    def with_run_action_devices(self, run_devices: tuple[RunDeviceView, ...]) -> DecisionGroup:
        """Bind indexed Actions from one trusted WorldState snapshot when available."""

        return self.with_action_device_ids(
            {device.device_id: device.device_id for device in run_devices}
        )

    def bind_reviewed(
        self,
        decisions: tuple[AgentDecision, ...],
        run_devices: tuple[RunDeviceView, ...],
    ) -> DecisionGroup:
        """Store governed parameters and bind their indexed Action entities."""

        return replace(self, effective_decisions=decisions).with_run_action_devices(run_devices)


def _require_non_empty(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} must be non-empty.")


def _normalize_timestamp(owner: object, attribute: str, field_name: str) -> None:
    """Replace one frozen lifecycle timestamp with its standard Shanghai form."""

    value = getattr(owner, attribute)
    _require_non_empty(value, field_name)
    object.__setattr__(owner, attribute, normalize_iso(value, field_name))


def _same_action_content(left: DecisionResult, right: DecisionResult) -> bool:
    """Compare only state projected into a World Action record."""

    return (
        left.decision_index == right.decision_index
        and left.kind == right.kind
        and left.status == right.status
        and left.operation == right.operation
        and left.result == right.result
        and left.error == right.error
        and left.not_dispatched == right.not_dispatched
    )


def _decision_device_id(
    decision: AgentDecision,
    result: DecisionResult | None,
    selected_device_ids: Mapping[str, str],
) -> str | None:
    if decision.kind == "select_entity" and result is not None:
        selected_device_id = result.result.get("device_id")
        if isinstance(selected_device_id, str) and selected_device_id:
            return selected_device_id
        if result.operation is not None:
            target = result.operation.target_description
            return target if isinstance(target, str) and target else None
        return None
    device_id: object | None = None
    if decision.kind == "device_action":
        device_id = decision.payload_mapping().get("device_id")
    elif result is not None and result.operation is not None:
        operation = result.operation
        if operation.kind == "device":
            device_id = operation.device_id or operation.target_id
    return selected_device_ids.get(device_id) if isinstance(device_id, str) else None


def advance_operation_evidence(
    previous: DecisionGroup | None,
    group: DecisionGroup,
    operation: OperationRef,
    *,
    occurred_at: str,
) -> DecisionGroup:
    """Advance the original Action when its Operation gains evidence."""
    if previous is None:
        return group
    before = next(
        (item for item in previous.results if item.decision_index == operation.decision_index), None
    )
    after = next(
        (item for item in group.results if item.decision_index == operation.decision_index), None
    )
    if (
        before is None
        or after is None
        or after.operation is None
        or after.operation.operation_id != operation.operation_id
        or after.source_sequence != before.source_sequence
    ):
        return group
    advanced = replace(
        after,
        source_sequence=before.source_sequence + 1,
        updated_at=next_iso(before.updated_at or group.created_at, current=occurred_at),
    )
    return replace(
        group, results=tuple(advanced if item is after else item for item in group.results)
    )
