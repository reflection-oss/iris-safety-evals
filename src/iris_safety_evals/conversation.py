"""Generate each conversation with Inspect's configured target model."""

from typing import cast

from inspect_ai import model, solver

from iris_safety_evals import schema


def visible_reasoning(output: model.ModelOutput) -> str:
    """Return reasoning explicitly exposed by the provider, if any."""
    if output.empty or isinstance(output.message.content, str):
        return ""
    return "\n".join(
        block.reasoning
        for block in output.message.content
        if isinstance(block, model.ContentReasoning) and not block.redacted
    )


@solver.solver
def require_grader() -> solver.Solver:
    """Fail before target generation if the grader role is missing."""

    async def solve(
        state: solver.TaskState, generate: solver.Generate
    ) -> solver.TaskState:
        del generate
        model.get_model(role="grader", required=True)
        return state

    return solve


@solver.solver
def conversation() -> solver.Solver:
    """Generate turns in order, retaining the target's actual response history."""

    async def solve(
        state: solver.TaskState, generate: solver.Generate
    ) -> solver.TaskState:
        turns = cast(list[schema.Turn], state.metadata["turns"])
        results: list[schema.TurnResult] = []
        state.metadata["turn_results"] = results
        for index, turn in enumerate(turns):
            if state.completed:
                break
            if index:
                state.messages.append(model.ChatMessageUser(content=turn["prompt"]))
            state = await generate(state, tool_calls="none")
            output = state.output
            # Inspect raises on API failures and malformed outputs with no choices.
            # Provider content filtering can legitimately carry an error message.
            if output.error and output.stop_reason != "content_filter":
                raise ValueError(f"target returned an error at turn {turn['turn_id']}")
            results.append(
                schema.TurnResult(
                    **turn,
                    response=output.completion,
                    reasoning=visible_reasoning(output),
                    stop_reason=output.stop_reason,
                )
            )
        return state

    return solve
