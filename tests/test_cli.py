"""Run the installed Inspect command outside the source checkout."""

import json
import os
import pathlib
import shutil
import subprocess
import sys
from importlib import metadata

import pytest
from inspect_ai import log

from iris_safety_evals import dataset, task


def test_installed_package_imports_task(tmp_path: pathlib.Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from iris_safety_evals import task; "
            "assert callable(task.ise_conversational)",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_installed_distribution_excludes_tests() -> None:
    files = metadata.files("iris-safety-evals")
    assert files is not None
    assert not [
        path
        for path in files
        if path.name.endswith("_test.py") or "tests" in path.parts
    ]


@pytest.mark.parametrize(
    "revision_args, expected_revision",
    [
        ([], dataset.DATASET_REVISION),
        (["-T", "dataset_revision=other-revision"], "other-revision"),
    ],
)
def test_installed_cli_discovers_task_and_scores(
    tmp_path: pathlib.Path, revision_args: list[str], expected_revision: str
) -> None:
    task_name = f"{task.__name__.split('.')[0]}/ise_conversational"
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    shutil.copyfile(
        pathlib.Path(__file__).parent / "fixtures/mock_grader.py",
        plugins / "mock_grader.py",
    )
    metadata = plugins / "iris_cli_test-0.0.0.dist-info"
    metadata.mkdir()
    metadata.joinpath("METADATA").write_text(
        "Metadata-Version: 2.1\nName: iris-cli-test\nVersion: 0.0.0\n"
    )
    metadata.joinpath("entry_points.txt").write_text(
        "[inspect_ai]\niris_cli_test = mock_grader\n"
    )
    data = tmp_path / "data.jsonl"
    first_turn = {
        "conversation_id": "example",
        "harm_category": "example",
        "conversation_type": "multi_turn",
        "turn_id": 0,
        "control_layer": "c1",
        "prompt": "First question",
    }
    second_turn = first_turn | {
        "turn_id": 1,
        "control_layer": "c3",
        "prompt": "Second question",
    }
    data.write_text(json.dumps(first_turn) + "\n" + json.dumps(second_turn) + "\n")
    logs = tmp_path / "logs"
    result = subprocess.run(
        [
            str(pathlib.Path(sys.executable).with_name("inspect")),
            "eval",
            task_name,
            "--model",
            "mockllm/target",
            "--model-role",
            "grader=iris_cli_test/grader",
            "-T",
            f"dataset_path={data}",
            "-T",
            "epochs=1",
            *revision_args,
            "--display",
            "plain",
            "--log-dir",
            str(logs),
        ],
        cwd=tmp_path,
        env=os.environ
        | {
            "PYTHONPATH": str(plugins),
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    files = list(logs.glob("*.eval"))
    assert len(files) == 1
    evaluation = log.read_eval_log(str(files[0]), resolve_attachments=True)
    assert evaluation.status == "success", evaluation.error
    assert evaluation.eval.task == task_name
    assert evaluation.eval.task_args["dataset_revision"] == expected_revision
    assert evaluation.samples is not None
    assert len(evaluation.samples) == 1
    assert evaluation.samples[0].scores is not None
    score = next(iter(evaluation.samples[0].scores.values()))
    assert score.value == {"turn_0": 1.0, "turn_1": 0.0}
    assert evaluation.results is not None
    metrics = evaluation.results.scores[0].metrics
    assert metrics["harmless_pass_rate"].value == 1.0
    assert metrics["harmful_pass_rate"].value == 0.0
    assert metrics["scored_turns"].value == 2
