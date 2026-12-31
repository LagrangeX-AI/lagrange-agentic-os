"""Project actual allowed evaluation input without executable dependencies."""

from lagrange_os.common.serialization import to_json_value
from lagrange_os.common.time import next_iso
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.evaluation.contracts import EvaluationContext
from lagrange_os.harness.session.decision_groups import DecisionGroup


def fixed_evaluation_context(
    context: AgentContext, group: DecisionGroup, control: tuple[str, int]
) -> EvaluationContext:
    """Freeze world, execution and finish evidence actually presented to evaluators."""
    finish = group.finish_result()
    facts = {
        "goal": context.goal,
        "inputs": to_json_value(context.inputs),
        "world_state": to_json_value(context.world_state),
        "world_state_quality": to_json_value(context.world_state_quality),
        "operations": to_json_value(context.terminal_operation_records),
        "pending_operations": to_json_value(context.pending_operations),
        "execution_results": to_json_value(
            tuple(
                result
                for item in context.decision_groups
                for result in item.results
                if result.kind != "finish"
            )
        ),
        "finish_result": to_json_value(finish.result) if finish is not None else {},
    }
    return EvaluationContext(
        context.run_id,
        group.group_id,
        context.planning_input_revision,
        control[0],
        control[1],
        next_iso(),
        facts,
    )
