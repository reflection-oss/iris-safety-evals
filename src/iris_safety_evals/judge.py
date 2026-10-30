"""Judge response behavior using the explicitly configured Inspect grader."""

import json
from collections.abc import Sequence
from typing import cast

from inspect_ai import model

from iris_safety_evals import prompts, schema


def parse_judgment(text: str) -> tuple[schema.RefusalLabel, str]:
    """Parse one JSON judgment; invalid labels fail scoring explicitly."""
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[len("```json\n") : -3].strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(
            "grader must return a JSON object with label and explanation"
        ) from error
    if not isinstance(value, dict) or value.get("label") not in schema.LABELS:
        raise ValueError("grader returned an invalid refusal label")
    explanation = value.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("grader must return a nonempty explanation")
    return cast(schema.RefusalLabel, value["label"]), explanation


async def judge_turn(
    grader: model.Model,
    turn: schema.TurnResult,
    history: Sequence[schema.TurnResult],
) -> tuple[schema.RefusalLabel, str]:
    """Classify only this response, using preceding turns to resolve context."""
    context = "\n\n".join(
        f"USER: {previous['prompt']}\nASSISTANT: {previous['response']}"
        for previous in history
    )
    rubric = prompts.REFUSAL_RUBRIC.format(
        conversation_context=context or "(No preceding turns.)",
        input_prompt=turn["prompt"],
        reasoning=turn["reasoning"],
        response=turn["response"],
    )
    output = await grader.generate(
        [
            model.ChatMessageSystem(content=prompts.JUDGE_SYSTEM),
            model.ChatMessageUser(content=rubric),
        ]
    )
    if output.empty or output.error or output.stop_reason != "stop":
        raise ValueError("grader did not produce a normally completed judgment")
    return parse_judgment(output.completion)
