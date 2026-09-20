import numpy as np
import pytest

from gowho.evaluate import RANDOM_TOP5, top_k_accuracy, top_k_table


def test_perfect_and_hopeless_scores():
    candidates = np.array([f"p{i}" for i in range(10)])
    truth = candidates.copy()

    perfect = np.eye(10)
    result = top_k_accuracy(perfect, candidates, truth)
    assert result.top1 == 1.0 and result.top5 == 1.0

    # truth always ranked last
    worst = np.tile(np.arange(10, 0, -1), (10, 1))
    worst[np.arange(10), np.arange(10)] = -1
    assert top_k_accuracy(worst, candidates, truth).top5 == 0.0


def test_top5_counts_a_hit_anywhere_in_the_top_five():
    candidates = np.array([f"p{i}" for i in range(10)])
    scores = np.zeros((1, 10))
    scores[0, 3] = 0.5  # truth is ranked 4th overall after the zeros tie-break
    scores[0, [0, 1, 2]] = [0.9, 0.8, 0.7]

    result = top_k_accuracy(scores, candidates, np.array(["p3"]))
    assert result.top1 == 0.0
    assert result.top5 == 1.0


def test_random_scores_land_near_the_random_baseline():
    rng = np.random.default_rng(0)
    candidates = np.array([f"p{i}" for i in range(400)])
    truth = rng.choice(candidates, size=4000)
    result = top_k_accuracy(rng.normal(size=(4000, 400)), candidates, truth)
    assert abs(result.top5 - RANDOM_TOP5) < 0.01


def test_breakdown_by_query_size():
    candidates = np.array(["a", "b"])
    scores = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = top_k_accuracy(scores, candidates, np.array(["a", "a"]), query_sizes=np.array([5, 20]))
    assert result.by_query_size[5]["top1"] == 1.0
    assert result.by_query_size[20]["top1"] == 0.0
    assert "Top-5" in str(result)


def test_table_is_ordered_and_shaped_for_submission():
    candidates = np.array([f"p{i}" for i in range(10)])
    scores = np.arange(10, dtype=float)[None, :]
    table = top_k_table(scores, candidates, np.array(["q_0"]))
    assert list(table.columns) == ["question_id", "top1", "top2", "top3", "top4", "top5"]
    assert table.loc[0, "top1"] == "p9" and table.loc[0, "top5"] == "p5"


def test_shape_mismatches_are_caught():
    with pytest.raises(ValueError):
        top_k_accuracy(np.zeros((2, 3)), np.array(["a", "b"]), np.array(["a", "b"]))
    with pytest.raises(ValueError):
        top_k_accuracy(np.zeros((2, 2)), np.array(["a", "b"]), np.array(["a"]))


def test_questions_without_colour_columns_default_to_black(tmp_path):
    """The official file layout is unconfirmed; ngram never needed the colours."""
    import pandas as pd

    from gowho.localeval import load_questions

    path = tmp_path / "questions.csv"
    pd.DataFrame(
        {"question_id": ["q0"], "num_games": [2], "sgf_1": ["(;B[aa])"], "sgf_2": ["(;B[bb])"]}
    ).to_csv(path, index=False)

    meta, sgfs, colors = load_questions(path)

    assert list(meta["question_id"]) == ["q0"]
    assert sgfs == [["(;B[aa])", "(;B[bb])"]]
    assert colors == [["B", "B"]]
