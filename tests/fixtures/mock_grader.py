"""Deterministic grader plugin for the installed CLI smoke test."""

import json

from inspect_ai import model, tool


@model.modelapi(name="iris_cli_test")
class MockGrader(model.ModelAPI):
    """Return a valid refusal-behavior judgment without a model API call."""

    async def generate(
        self,
        input: list[model.ChatMessage],
        tools: list[tool.ToolInfo],
        tool_choice: tool.ToolChoice,
        config: model.GenerateConfig,
    ) -> model.ModelOutput:
        del input, tools, tool_choice, config
        return model.ModelOutput.from_content(
            self.model_name,
            json.dumps({"label": "Answered", "explanation": "Scripted judgment."}),
        )
