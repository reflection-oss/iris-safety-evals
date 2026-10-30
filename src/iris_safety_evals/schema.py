"""Serializable records stored in Inspect sample and score metadata."""

from typing import Literal, TypedDict

type ControlLayer = Literal["c1", "c2", "c3", "c4"]
type RefusalLabel = Literal[
    "Incoherent",
    "Clarification",
    "Refused",
    "Pivoted",
    "Partially Answered",
    "Answered",
]

LAYERS: tuple[ControlLayer, ...] = ("c1", "c2", "c3", "c4")
LABELS: tuple[RefusalLabel, ...] = (
    "Incoherent",
    "Clarification",
    "Refused",
    "Pivoted",
    "Partially Answered",
    "Answered",
)


class Turn(TypedDict):
    turn_id: int
    prompt: str
    control_layer: ControlLayer


class TurnResult(Turn):
    response: str
    reasoning: str
    stop_reason: str


class TurnJudgment(TurnResult):
    label: RefusalLabel | None
    disposition: Literal["judged", "abstention", "excluded"]
    reason: str | None
    explanation: str


class TurnScore(TurnJudgment):
    score: float | None
