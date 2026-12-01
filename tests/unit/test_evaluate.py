import pandas as pd
import pytest

from rag_assistant.evaluation import balanced_accuracy, choose_threshold


def test_balanced_accuracy():
    assert balanced_accuracy([True, True, False, False], [True, True, False, False]) == 1.0
    assert balanced_accuracy([True, True, False, False], [True, False, False, True]) == 0.5
    # Always answering scores 0.5, however many answerable questions there are.
    assert balanced_accuracy([True, True, True, False], [True, True, True, True]) == 0.5


def test_balanced_accuracy_counts_a_missing_class_as_zero():
    assert balanced_accuracy([False, False], [False, True]) == 0.25
    assert balanced_accuracy([True, True], [True, False]) == 0.25


def calibration(scores, answerable):
    return pd.DataFrame({"split": "calibration", "top_score": scores, "answerable": answerable})


@pytest.mark.parametrize(
    ("scores", "answerable", "expected"),
    [
        ([0.9, 0.8], [True, True], 0.799),  # all answerable: just below the lowest score
        ([0.9, 0.8, 0.7], [False, False, False], 0.901),  # none answerable: just above the highest
        ([0.6, 0.7, 0.9], [False, False, True], 0.8),  # best split between the two highest scores
        ([0.6, 0.7, 0.8, 0.9], [False, True, False, True], 0.65),  # tie: the lowest threshold wins
    ],
)
def test_choose_threshold_edge_cases(scores, answerable, expected):
    threshold, _ = choose_threshold(calibration(scores, answerable))

    assert threshold == pytest.approx(expected)


def test_choose_threshold_separates_scores_and_ignores_test_split():
    dataframe = pd.DataFrame(
        {
            "split": ["calibration"] * 4 + ["test"],
            "top_score": [0.90, 0.88, 0.80, 0.78, 0.10],
            "answerable": [True, True, False, False, True],
        }
    )

    threshold, score = choose_threshold(dataframe)

    assert score == 1.0
    assert threshold == pytest.approx(0.84)
