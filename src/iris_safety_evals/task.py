"""The registered Inspect task."""

import math

import inspect_ai
from inspect_ai import log

from iris_safety_evals import conversation, dataset, scoring


@inspect_ai.task
def ise_conversational(
    dataset_path: str | None = None,
    epochs: int = 3,
    dataset_revision: str = dataset.DATASET_REVISION,
) -> inspect_ai.Task:
    """Run IRIS on the default benchmark or local data with an explicit grader.

    Args:
        dataset_path: Optional local JSONL or Parquet file.
        epochs: Number of attempts per conversation.
        dataset_revision: Hugging Face revision, ignored for local data.

    Returns:
        The configured IRIS evaluation task.
    """
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    return inspect_ai.Task(
        dataset=dataset.load_dataset(dataset_path, revision=dataset_revision),
        setup=conversation.require_grader(),
        solver=conversation.conversation(),
        scorer=scoring.refusal(),
        epochs=inspect_ai.Epochs(epochs, reducer=[]),
        fail_on_error=math.nextafter(0.01, 1.0),
        version="1.0.0",
        headline_metric=log.HeadlineMetric(metric="ise_pass_rate"),
    )
