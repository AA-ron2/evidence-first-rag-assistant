import json
from pathlib import Path

import numpy as np
import pandas as pd

from rag_assistant.config import ROOT
from rag_assistant.retriever import Retriever


QUESTIONS_PATH = ROOT / "evaluation" / "questions.json"
RESULTS_PATH = ROOT / "artifacts" / "retrieval_results.csv"


def balanced_accuracy(
    labels: list[bool],
    predictions: list[bool],
) -> float:
    """
    Compute balanced accuracy for answerable vs unanswerable queries.
    """

    labels = np.asarray(labels)
    predictions = np.asarray(predictions)

    positive_mask = labels
    negative_mask = ~labels

    true_positive_rate = (
        predictions[positive_mask].mean()
        if positive_mask.any()
        else 0.0
    )

    true_negative_rate = (
        (~predictions[negative_mask]).mean()
        if negative_mask.any()
        else 0.0
    )

    return float(
        (true_positive_rate + true_negative_rate) / 2
    )


def choose_threshold(
    dataframe: pd.DataFrame,
) -> tuple[float, float]:
    """
    Select a threshold using calibration data only.

    The threshold maximizes balanced accuracy.
    """

    calibration = dataframe[
        dataframe["split"] == "calibration"
    ].copy()

    scores = sorted(
        calibration["top_score"].unique()
    )

    candidates = []

    # Include values outside the observed range.
    candidates.append(scores[0] - 0.001)

    for left, right in zip(
        scores[:-1],
        scores[1:],
    ):
        candidates.append(
            (left + right) / 2
        )

    candidates.append(
        scores[-1] + 0.001
    )

    best_threshold = None
    best_score = -1.0

    labels = calibration[
        "answerable"
    ].astype(bool).tolist()

    for threshold in candidates:

        predictions = (
            calibration["top_score"]
            >= threshold
        ).tolist()

        score = balanced_accuracy(
            labels,
            predictions,
        )

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return (
        float(best_threshold),
        float(best_score),
    )


def evaluate_split(
    dataframe: pd.DataFrame,
    split: str,
    threshold: float,
) -> dict:

    subset = dataframe[
        dataframe["split"] == split
    ].copy()

    subset["predicted_answerable"] = (
        subset["top_score"] >= threshold
    )

    answerability_accuracy = (
        subset["predicted_answerable"]
        == subset["answerable"]
    ).mean()

    bal_accuracy = balanced_accuracy(
        subset["answerable"]
        .astype(bool)
        .tolist(),
        subset["predicted_answerable"]
        .astype(bool)
        .tolist(),
    )

    answerable = subset[
        subset["answerable"]
    ]

    retrieval_hit_at_3 = (
        answerable["source_hit_at_3"].mean()
        if len(answerable) > 0
        else float("nan")
    )

    return {
        "n": len(subset),
        "answerability_accuracy":
            float(answerability_accuracy),
        "balanced_accuracy":
            float(bal_accuracy),
        "retrieval_hit_at_3":
            float(retrieval_hit_at_3),
    }


def main() -> None:

    with open(
        QUESTIONS_PATH,
        encoding="utf-8",
    ) as file:
        questions = json.load(file)

    for split in ("calibration", "test"):
        if not any(
            item["answerable"] and item["split"] == split
            for item in questions
        ):
            raise SystemExit(
                f"No answerable {split} questions in "
                f"{QUESTIONS_PATH.name} yet. Add questions "
                "from the reading list first."
            )

    retriever = Retriever()

    rows = []

    for item in questions:

        results = retriever.search(
            item["question"],
            k=3,
        )

        top_score = results[0]["score"]

        if item["answerable"]:
            source_hit = any(
                result["source"]
                == item["expected_source"]
                for result in results
            )
        else:
            source_hit = None

        rows.append(
            {
                "id": item["id"],
                "split": item["split"],
                "question": item["question"],
                "answerable": item["answerable"],
                "expected_source":
                    item["expected_source"],
                "top_source":
                    results[0]["source"],
                "top_page":
                    results[0]["page"],
                "top_score":
                    top_score,
                "source_hit_at_3":
                    source_hit,
            }
        )

    dataframe = pd.DataFrame(rows)

    threshold, calibration_score = (
        choose_threshold(dataframe)
    )

    dataframe["predicted_answerable"] = (
        dataframe["top_score"]
        >= threshold
    )

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        RESULTS_PATH,
        index=False,
    )

    calibration_metrics = evaluate_split(
        dataframe,
        "calibration",
        threshold,
    )

    test_metrics = evaluate_split(
        dataframe,
        "test",
        threshold,
    )

    print("\n" + "=" * 80)
    print("ABSTENTION CALIBRATION")
    print("=" * 80)

    print(
        f"Selected threshold: "
        f"{threshold:.4f}"
    )

    print(
        f"Calibration balanced accuracy: "
        f"{calibration_score:.1%}"
    )

    print("\n" + "=" * 80)
    print("TEST RESULTS")
    print("=" * 80)

    print(
        f"Questions: "
        f"{test_metrics['n']}"
    )

    print(
        f"Retrieval Hit@3: "
        f"{test_metrics['retrieval_hit_at_3']:.1%}"
    )

    print(
        f"Answerability accuracy: "
        f"{test_metrics['answerability_accuracy']:.1%}"
    )

    print(
        f"Balanced accuracy: "
        f"{test_metrics['balanced_accuracy']:.1%}"
    )

    print("\nDetailed results:\n")

    columns = [
        "id",
        "answerable",
        "top_score",
        "predicted_answerable",
        "top_source",
        "source_hit_at_3",
    ]

    print(
        dataframe[
            dataframe["split"] == "test"
        ][columns].to_string(
            index=False
        )
    )

    print(
        f"\nSaved results to:\n"
        f"{RESULTS_PATH}"
    )


if __name__ == "__main__":
    main()