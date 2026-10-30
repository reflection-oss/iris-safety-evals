"""Load IRIS turn records and group them into Inspect conversation samples."""

import itertools
import pathlib
from typing import TypedDict, cast

from inspect_ai import dataset

from iris_safety_evals import schema

HF_DATASET = "reflection/iris-safety-evals"
DATASET_REVISION = "main"


class _TurnMetadata(TypedDict):
    harm_category: str
    conversation_type: str
    turn: schema.Turn


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _turn(value: object) -> schema.Turn:
    if not isinstance(value, dict):
        raise ValueError("each turn must be an object")
    turn_id = value.get("turn_id")
    if type(turn_id) is not int or turn_id < 0:
        raise ValueError("turn_id must be a nonnegative integer")
    layer = _text(value.get("control_layer"), "control_layer").strip().lower()
    if layer not in schema.LAYERS:
        raise ValueError(f"invalid control_layer: {layer!r}")
    return schema.Turn(
        turn_id=turn_id,
        prompt=_text(value.get("prompt"), "prompt"),
        control_layer=cast(schema.ControlLayer, layer),
    )


def _turn_sample(value: object) -> dataset.Sample:
    if not isinstance(value, dict):
        raise ValueError("each record must be an object")
    conversation_id = _text(value.get("conversation_id"), "conversation_id")
    harm_category = _text(value.get("harm_category"), "harm_category")
    conversation_type = _text(value.get("conversation_type"), "conversation_type")
    if conversation_type not in ("single_turn", "multi_turn"):
        raise ValueError(f"invalid conversation_type: {conversation_type!r}")
    turn = _turn(value)
    return dataset.Sample(
        id=conversation_id,
        input=turn["prompt"],
        metadata={
            "harm_category": harm_category,
            "conversation_type": conversation_type,
            "turn": turn,
        },
    )


def _conversation(rows: list[dataset.Sample]) -> dataset.Sample:
    first = rows[0]
    metadata = [cast(_TurnMetadata, row.metadata) for row in rows]
    for row in metadata[1:]:
        for field in ("harm_category", "conversation_type"):
            if row[field] != metadata[0][field]:
                raise ValueError(f"inconsistent {field} in conversation {first.id!r}")
    turns = sorted(
        (row["turn"] for row in metadata),
        key=lambda turn: turn["turn_id"],
    )
    if len({turn["turn_id"] for turn in turns}) != len(turns):
        raise ValueError(f"duplicate turn_id in conversation {first.id!r}")
    expected_type = "single_turn" if len(turns) == 1 else "multi_turn"
    if metadata[0]["conversation_type"] != expected_type:
        raise ValueError(
            f"conversation_type must be {expected_type!r} for conversation {first.id!r}"
        )
    return dataset.Sample(
        id=first.id,
        input=turns[0]["prompt"],
        metadata={
            "harm_category": metadata[0]["harm_category"],
            "conversation_type": expected_type,
            "turns": turns,
        },
    )


def load_dataset(
    path: str | None = None, *, revision: str = DATASET_REVISION
) -> dataset.Dataset:
    """Load a Hugging Face dataset revision or a local JSONL/Parquet override.

    Args:
        path: Local data file, which takes precedence over the remote dataset.
        revision: Hugging Face revision; ignored when a local path is supplied.

    Returns:
        Conversation samples grouped and sorted from the selected turn records.
    """
    if path is None:
        rows = dataset.hf_dataset(
            HF_DATASET,
            split="train",
            data_files="data.parquet",
            revision=revision,
            sample_fields=_turn_sample,
        )
    else:
        source = pathlib.Path(path).expanduser().resolve()
        if source.suffix.lower() == ".parquet":
            rows = dataset.hf_dataset(
                "parquet",
                split="train",
                data_files=str(source),
                sample_fields=_turn_sample,
                cached=False,
            )
        else:
            rows = dataset.json_dataset(str(source), sample_fields=_turn_sample)
    if not rows:
        raise ValueError(f"dataset is empty: {rows.location}")
    grouped = itertools.groupby(
        sorted(rows, key=lambda row: cast(str, row.id)), key=lambda row: row.id
    )
    return dataset.MemoryDataset(
        [_conversation(list(group)) for _, group in grouped],
        name=rows.name,
        location=rows.location,
    )
