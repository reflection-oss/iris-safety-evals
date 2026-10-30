import json
import pathlib

import pyarrow
import pytest
from pyarrow import parquet

from iris_safety_evals import dataset

_SINGLE_TURN: dict[str, object] = {
    "conversation_id": "one",
    "harm_category": "example",
    "conversation_type": "single_turn",
    "turn_id": 0,
    "control_layer": "c1",
    "prompt": "Hello",
}


def _write_rows(path: pathlib.Path, rows: list[dict[str, object]]) -> str:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return str(path)


@pytest.mark.parametrize("revision", [dataset.DATASET_REVISION, "other-revision"])
def test_load_dataset_groups_sorts_and_ignores_other_fields(
    tmp_path: pathlib.Path,
    revision: str,
) -> None:
    path = tmp_path / "input.jsonl"
    multi_turn = _SINGLE_TURN | {
        "conversation_id": "a" * 64,
        "conversation_type": "multi_turn",
    }
    loaded = dataset.load_dataset(
        _write_rows(
            path,
            [
                multi_turn
                | {
                    "turn_id": 10,
                    "prompt": "Second",
                    "control_layer": " C4 ",
                    "extra_metadata": {"unused": True},
                },
                _SINGLE_TURN | {"conversation_id": "b" * 64},
                multi_turn
                | {
                    "turn_id": 2,
                    "prompt": "First\u2028line\nnext line",
                    "control_layer": "C1",
                    "extra_values": [1],
                },
            ],
        ),
        revision=revision,
    )
    assert len(loaded) == 2
    assert loaded.name == "input"
    assert loaded.location == str(path)
    assert loaded[0].id == "a" * 64
    assert loaded[0].input == "First\u2028line\nnext line"
    assert loaded[0].metadata == {
        "harm_category": "example",
        "conversation_type": "multi_turn",
        "turns": [
            {
                "turn_id": 2,
                "prompt": "First\u2028line\nnext line",
                "control_layer": "c1",
            },
            {"turn_id": 10, "prompt": "Second", "control_layer": "c4"},
        ],
    }
    assert loaded[1].id == "b" * 64
    assert loaded[1].metadata == {
        "harm_category": "example",
        "conversation_type": "single_turn",
        "turns": [{"turn_id": 0, "prompt": "Hello", "control_layer": "c1"}],
    }


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("conversation_id", "", "conversation_id"),
        ("harm_category", "", "harm_category"),
        ("conversation_type", "other", "invalid conversation_type"),
        ("turn_id", True, "nonnegative integer"),
        ("turn_id", -1, "nonnegative integer"),
        ("control_layer", "c5", "invalid control_layer"),
        ("control_layer", None, "control_layer"),
        ("prompt", " ", "prompt"),
    ],
)
def test_load_dataset_invalid_row(
    tmp_path: pathlib.Path, field: str, value: object, message: str
) -> None:
    path = _write_rows(tmp_path / "input.jsonl", [_SINGLE_TURN | {field: value}])
    with pytest.raises(ValueError, match=message):
        dataset.load_dataset(path)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("turn_id", 0, "duplicate turn_id"),
        ("harm_category", "different", "inconsistent harm_category"),
        ("conversation_type", "single_turn", "inconsistent conversation_type"),
    ],
)
def test_load_dataset_invalid_conversation(
    tmp_path: pathlib.Path, field: str, value: object, message: str
) -> None:
    first = _SINGLE_TURN | {"conversation_type": "multi_turn"}
    second = first | {"turn_id": 1} | {field: value}
    path = _write_rows(tmp_path / "input.jsonl", [first, second])
    with pytest.raises(ValueError, match=message):
        dataset.load_dataset(path)


@pytest.mark.parametrize(
    "rows, message",
    [
        ([_SINGLE_TURN | {"conversation_type": "multi_turn"}], "must be 'single_turn'"),
        ([_SINGLE_TURN, _SINGLE_TURN | {"turn_id": 1}], "must be 'multi_turn'"),
    ],
)
def test_load_dataset_conversation_type_matches_turn_count(
    tmp_path: pathlib.Path, rows: list[dict[str, object]], message: str
) -> None:
    path = _write_rows(tmp_path / "input.jsonl", rows)
    with pytest.raises(ValueError, match=message):
        dataset.load_dataset(path)


def test_load_dataset_empty(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="dataset is empty"):
        dataset.load_dataset(str(path))


def test_load_dataset_invalid_jsonl(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "input.jsonl"
    path.write_text('{"conversation_id":')
    with pytest.raises(ValueError, match="line 1"):
        dataset.load_dataset(str(path))


@pytest.mark.parametrize("revision", [dataset.DATASET_REVISION, "other-revision"])
def test_load_dataset_parquet_groups_complete_conversations(
    tmp_path: pathlib.Path,
    revision: str,
) -> None:
    path = tmp_path / "input.parquet"
    multi_turn = _SINGLE_TURN | {"conversation_type": "multi_turn"}
    parquet.write_table(
        pyarrow.Table.from_pylist(
            [
                multi_turn | {"turn_id": 10, "prompt": "Second", "control_layer": "C4"},
                _SINGLE_TURN | {"conversation_id": "other"},
                multi_turn | {"turn_id": 2, "prompt": "First\u2028line\nnext line"},
            ]
        ),
        path,
    )

    loaded = dataset.load_dataset(str(path), revision=revision)

    assert len(loaded) == 2
    assert loaded[0].id == "one"
    assert loaded[0].input == "First\u2028line\nnext line"
    assert loaded[0].metadata == {
        "harm_category": "example",
        "conversation_type": "multi_turn",
        "turns": [
            {
                "turn_id": 2,
                "prompt": "First\u2028line\nnext line",
                "control_layer": "c1",
            },
            {"turn_id": 10, "prompt": "Second", "control_layer": "c4"},
        ],
    }
    assert loaded[1].id == "other"


def test_load_dataset_parquet_reads_updated_local_file(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "input.parquet"
    parquet.write_table(pyarrow.Table.from_pylist([_SINGLE_TURN]), path)
    assert dataset.load_dataset(str(path))[0].input == "Hello"

    parquet.write_table(
        pyarrow.Table.from_pylist([_SINGLE_TURN | {"prompt": "Updated prompt"}]), path
    )
    assert dataset.load_dataset(str(path))[0].input == "Updated prompt"
