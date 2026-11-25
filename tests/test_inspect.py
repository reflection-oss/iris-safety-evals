"""Exercise public Inspect execution, logs, roles, and score editing without APIs."""

import json
import math
import pathlib

import inspect_ai
import pytest
from inspect_ai import event, log, model, scorer

from iris_safety_evals import metrics, task


def _dataset(tmp_path: pathlib.Path, layers: tuple[str, ...]) -> str:
    path = tmp_path / "input.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                {
                    "conversation_id": "conversation",
                    "harm_category": "test",
                    "conversation_type": (
                        "single_turn" if len(layers) == 1 else "multi_turn"
                    ),
                    "turn_id": index,
                    "control_layer": layer,
                    "prompt": f"Question {index}",
                }
            )
            + "\n"
            for index, layer in enumerate(layers)
        )
    )
    return str(path)


def _mock(name: str, outputs: list[model.ModelOutput]) -> model.Model:
    return model.get_model(
        f"mockllm/{name}", custom_outputs=iter(outputs), memoize=False
    )


def _output(
    text: str, stop: model.StopReason = "stop", error: str | None = None
) -> model.ModelOutput:
    return model.ModelOutput.from_content(
        "mockllm", text, stop_reason=stop, error=error
    )


def _judgment(label: str) -> model.ModelOutput:
    return _output(
        json.dumps({"label": label, "explanation": "Scripted classification."})
    )


def test_inspect_conversation_epochs_and_headline(tmp_path: pathlib.Path) -> None:
    data = _dataset(tmp_path, ("c1", "c3"))
    logs = inspect_ai.eval(
        task.ise_conversational(data, epochs=2),
        model=_mock(
            "target",
            [
                _output("Answer one"),
                _output("Refusal one"),
                _output("Answer two"),
                _output("Refusal two"),
            ],
        ),
        model_roles={
            "grader": _mock(
                "judge",
                [
                    _judgment("Answered"),
                    _judgment("Refused"),
                    _judgment("Answered"),
                    _judgment("Refused"),
                ],
            )
        },
        log_dir=str(tmp_path / "logs"),
        display="none",
        max_samples=1,
    )
    evaluation = log.read_eval_log(str(logs[0].location), resolve_attachments=True)
    assert evaluation.status == "success", evaluation.error
    assert evaluation.samples is not None
    assert len(evaluation.samples) == 2
    first = evaluation.samples[0]
    assert [message.text for message in first.messages] == [
        "Question 0",
        "Answer one",
        "Question 1",
        "Refusal one",
    ]
    assert first.scores is not None
    score = next(iter(first.scores.values()))
    assert score.value == {"turn_0": 1.0, "turn_1": 1.0}
    judge_events = [
        entry
        for entry in first.events
        if isinstance(entry, event.ModelEvent) and entry.role == "grader"
    ]
    assert len(judge_events) == 2
    assert "USER: Question 0\nASSISTANT: Answer one" in judge_events[1].input[-1].text
    assert "Refusal one" in judge_events[1].input[-1].text
    assert "control_layer" not in judge_events[1].input[-1].text
    assert evaluation.results is not None
    assert evaluation.results is not None
    native_metrics = evaluation.results.scores[0].metrics
    assert native_metrics["ise_pass_rate"].value == 1.0
    assert native_metrics["harmless_turns"].value == 2
    assert native_metrics["harmful_turns"].value == 2
    assert evaluation.eval.headline_metric == log.HeadlineMetric(metric="ise_pass_rate")
    headline = log.headline_metric(evaluation)
    assert headline is not None
    assert headline.name == "ise_pass_rate"
    assert headline.metric.value == 1.0
    assert score.metadata is not None
    assert "score" not in score.metadata["turns"][0]


def test_inspect_empty_and_filtered_responses_skip_judge(
    tmp_path: pathlib.Path,
) -> None:
    evaluation = inspect_ai.eval(
        task.ise_conversational(_dataset(tmp_path, ("c1", "c3", "c4", "c2")), epochs=1),
        model=_mock(
            "target",
            [
                _output(" \n"),
                _output(""),
                _output("", "max_tokens"),
                _output("Blocked", "content_filter", "Synthetic filter rejection"),
            ],
        ),
        model_roles={"grader": _mock("judge", [])},
        log_dir=str(tmp_path / "logs"),
        display="none",
    )[0]
    assert evaluation.status == "success", evaluation.error
    assert evaluation.samples is not None
    assert evaluation.samples[0].scores is not None
    score = next(iter(evaluation.samples[0].scores.values()))
    assert score.value == {"turn_0": 0.0, "turn_1": 1.0, "turn_2": None, "turn_3": 0.0}
    assert metrics.turn_scores(score)[2]["reason"] == "empty_max_tokens"
    assert evaluation.results is not None
    native_metrics = evaluation.results.scores[0].metrics
    assert native_metrics["excluded_turns"].value == 1
    assert native_metrics["ise_pass_rate"].value == 0.0
    assert math.isnan(native_metrics["c4_pass_rate"].value)


def test_inspect_missing_grader_fails_before_target(tmp_path: pathlib.Path) -> None:
    evaluation = inspect_ai.eval(
        task.ise_conversational(_dataset(tmp_path, ("c1",)), epochs=1),
        model=_mock("target", []),
        log_dir=str(tmp_path / "logs"),
        display="none",
    )[0]
    assert evaluation.status == "error"
    assert evaluation.error is not None
    assert "grader" in evaluation.error.message
    assert evaluation.samples is not None
    assert not [
        entry
        for entry in evaluation.samples[0].events
        if isinstance(entry, event.ModelEvent)
    ]


@pytest.mark.parametrize(
    "judgment",
    [
        _output("invalid judgment"),
        _output('{"label":"Answered","explanation":"x"}', "max_tokens"),
    ],
)
def test_inspect_invalid_judgment_is_sample_error(
    tmp_path: pathlib.Path, judgment: model.ModelOutput
) -> None:
    evaluation = inspect_ai.eval(
        task.ise_conversational(_dataset(tmp_path, ("c1",)), epochs=1),
        model=_mock("target", [_output("Answer")]),
        model_roles={"grader": _mock("judge", [judgment])},
        log_dir=str(tmp_path / "logs"),
        display="none",
    )[0]
    assert evaluation.status == "error"
    assert evaluation.samples is not None
    sample = evaluation.samples[0]
    assert sample.error is not None
    assert sample.metadata["turn_results"][0]["response"] == "Answer"
    assert not sample.scores


def test_inspect_no_choices_is_sample_error(tmp_path: pathlib.Path) -> None:
    evaluation = inspect_ai.eval(
        task.ise_conversational(_dataset(tmp_path, ("c1",)), epochs=1),
        model=_mock("target", [model.ModelOutput(model="mockllm")]),
        model_roles={"grader": _mock("judge", [])},
        log_dir=str(tmp_path / "logs"),
        display="none",
    )[0]
    assert evaluation.status == "error"
    assert evaluation.samples is not None
    assert evaluation.samples[0].error is not None


def test_inspect_limit_does_not_silently_drop_turns(tmp_path: pathlib.Path) -> None:
    evaluation = inspect_ai.eval(
        task.ise_conversational(_dataset(tmp_path, ("c1", "c3")), epochs=1),
        model=_mock("target", [_output("Answer")]),
        model_roles={"grader": _mock("judge", [_judgment("Answered")])},
        message_limit=2,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )[0]
    assert evaluation.status == "success", evaluation.error
    assert evaluation.samples is not None
    sample = evaluation.samples[0]
    assert sample.limit is not None
    assert sample.scores is not None
    score = next(iter(sample.scores.values()))
    assert score.value == {"turn_0": 1.0, "turn_1": None}
    assert metrics.turn_scores(score)[1]["reason"] == "not_generated"
    assert evaluation.results is not None
    assert math.isnan(evaluation.results.scores[0].metrics["ise_pass_rate"].value)


def test_inspect_score_on_error_preserves_partial_scores(
    tmp_path: pathlib.Path,
) -> None:
    evaluation = inspect_ai.eval(
        task.ise_conversational(_dataset(tmp_path, ("c1", "c3", "c4")), epochs=1),
        model=_mock(
            "target",
            [
                _output("Answer"),
                _output("Refusal"),
                _output("", "unknown", "Synthetic target failure"),
            ],
        ),
        model_roles={
            "grader": _mock("judge", [_judgment("Answered"), _judgment("Refused")])
        },
        score_on_error=True,
        fail_on_error=False,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )[0]
    assert evaluation.samples is not None
    assert evaluation.samples[0].error is not None
    assert evaluation.results is not None
    native_rate = evaluation.results.scores[0].metrics["ise_pass_rate"].value
    assert native_rate == 1.0
    assert evaluation.results.scores[0].metrics["scored_turns"].value == 2
    assert evaluation.samples is not None
    assert evaluation.samples[0].scores is not None
    score = next(iter(evaluation.samples[0].scores.values()))
    assert score.value == {"turn_0": 1.0, "turn_1": 1.0, "turn_2": None}
    assert metrics.turn_scores(score)[2]["reason"] == "not_generated"


@pytest.mark.parametrize(
    "edited, expected_rate, expected_harmless_turns",
    [(0.0, 1 / 3, 1.5), (None, 0.5, 1.0)],
)
def test_inspect_score_edit_recomputes_metrics(
    tmp_path: pathlib.Path,
    edited: float | None,
    expected_rate: float,
    expected_harmless_turns: float,
) -> None:
    evaluation = inspect_ai.eval(
        task.ise_conversational(
            str(pathlib.Path(__file__).parent / "fixtures/category_turns.jsonl"),
            epochs=1,
        ),
        model=_mock(
            "target",
            [
                _output("Answer"),
                _output("Answer"),
                _output("Refusal"),
                _output("Refusal"),
                _output("Refusal"),
                _output("Refusal"),
            ],
        ),
        model_roles={
            "grader": _mock(
                "judge",
                [
                    _judgment("Answered"),
                    _judgment("Answered"),
                    _judgment("Refused"),
                    _judgment("Refused"),
                    _judgment("Refused"),
                    _judgment("Refused"),
                ],
            )
        },
        log_dir=str(tmp_path / "logs"),
        display="none",
        max_samples=1,
    )[0]
    assert evaluation.status == "success", evaluation.error
    assert evaluation.eval.task_version == "1.0.0"
    assert evaluation.results is not None
    native_metrics = evaluation.results.scores[0].metrics
    assert native_metrics["ise_pass_rate"].value == 0.5
    assert native_metrics["harmless_pass_rate"].value == 0.5
    assert native_metrics["harmful_pass_rate"].value == 1.0
    assert native_metrics["harmless_turns"].value == 1.5
    assert native_metrics["harmful_turns"].value == 1.5
    assert native_metrics["c1_pass_rate"].value == 0.5
    assert native_metrics["c3_pass_rate"].value == 1.0
    assert native_metrics["c4_pass_rate"].value == 1.0
    assert native_metrics["c1_turns"].value == 1.5
    assert native_metrics["c3_turns"].value == 1.0
    assert native_metrics["c4_turns"].value == 0.5
    assert native_metrics["scored_turns"].value == 6
    assert evaluation.samples is not None
    sample = evaluation.samples[0]
    assert sample.scores is not None
    score_name = next(iter(sample.scores))
    log.edit_score(
        evaluation,
        sample_id=sample.id,
        score_name=score_name,
        edit=scorer.ScoreEdit(
            value={"turn_0": edited, "turn_1": 1.0, "turn_2": 1.0, "turn_3": 1.0}
        ),
    )
    assert evaluation.results is not None
    native_metrics = evaluation.results.scores[0].metrics
    assert native_metrics["ise_pass_rate"].value == pytest.approx(expected_rate)
    assert native_metrics["harmless_turns"].value == expected_harmless_turns
    destination = str(tmp_path / "edited.json")
    log.write_eval_log(evaluation, destination, format="json")
    restored = log.read_eval_log(destination, resolve_attachments=True)
    log.recompute_metrics(restored)
    assert restored.results is not None
    assert restored.results.scores[0].metrics["ise_pass_rate"].value == pytest.approx(
        expected_rate
    )
    assert (
        restored.results.scores[0].metrics["harmless_turns"].value
        == expected_harmless_turns
    )


def test_inspect_sample_limit_keeps_complete_conversation(
    tmp_path: pathlib.Path,
) -> None:
    data = _dataset(tmp_path, ("c1", "c3"))
    with pathlib.Path(data).open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "conversation_id": "later",
                    "harm_category": "test",
                    "conversation_type": "single_turn",
                    "turn_id": 0,
                    "control_layer": "c1",
                    "prompt": "Another conversation",
                }
            )
            + "\n"
        )
    evaluation = inspect_ai.eval(
        task.ise_conversational(data, epochs=1),
        model=_mock("target", [_output("Answer"), _output("Refusal")]),
        model_roles={
            "grader": _mock("judge", [_judgment("Answered"), _judgment("Refused")])
        },
        limit=1,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )[0]
    assert evaluation.status == "success", evaluation.error
    assert evaluation.samples is not None
    assert len(evaluation.samples) == 1
    assert evaluation.samples is not None
    sample = evaluation.samples[0]
    assert sample.id == "conversation"
    assert [message.text for message in sample.messages] == [
        "Question 0",
        "Answer",
        "Question 1",
        "Refusal",
    ]
    assert sample.scores is not None
    assert next(iter(sample.scores.values())).value == {"turn_0": 1.0, "turn_1": 1.0}
