import numpy as np
import pytest

from gowho.evaluate import (
    RANDOM_TOP5,
    accuracy_by_group,
    retrieval_loss,
    top_k_accuracy,
    top_k_table,
)

RANK_WEIGHTS = [1.0, np.exp(-1), np.exp(-2), np.exp(-3), np.exp(-4)]


def test_retrieval_loss_bounds():
    candidates = np.array([f"p{i}" for i in range(400)])
    truth = np.array(["p3", "p7"])

    flat = retrieval_loss(np.zeros((2, 400)), candidates, truth, scale=32.0)
    np.testing.assert_allclose(flat, np.log(400))

    sure = np.full((2, 400), -1.0)
    sure[0, 3] = sure[1, 7] = 1.0
    assert np.all(retrieval_loss(sure, candidates, truth, scale=32.0) < 1e-20)

    # Confidently wrong costs far more than knowing nothing.
    wrong = np.full((2, 400), -1.0)
    wrong[:, 0] = 1.0
    assert np.all(retrieval_loss(wrong, candidates, truth, scale=32.0) > np.log(400))

    with pytest.raises(ValueError, match="not among the candidates"):
        retrieval_loss(np.zeros((1, 400)), candidates, np.array(["nobody"]), scale=32.0)


def test_loss_is_averaged_overall_and_by_query_size():
    candidates = np.array(["a", "b"])
    result = top_k_accuracy(
        np.zeros((3, 2)),
        candidates,
        np.array(["a", "a", "b"]),
        query_sizes=np.array([5, 5, 20]),
        loss=np.array([1.0, 3.0, 5.0]),
    )
    assert result.loss == pytest.approx(3.0)
    assert result.by_query_size[5]["loss"] == pytest.approx(2.0)
    assert result.by_query_size[20]["loss"] == pytest.approx(5.0)
    assert "Loss 3.0000" in str(result)

    assert top_k_accuracy(np.zeros((1, 2)), candidates, np.array(["a"])).loss is None
    with pytest.raises(ValueError, match="loss has shape"):
        top_k_accuracy(np.zeros((1, 2)), candidates, np.array(["a"]), loss=np.zeros(2))


def test_perfect_and_hopeless_scores():
    candidates = np.array([f"p{i}" for i in range(10)])
    truth = candidates.copy()

    perfect = np.eye(10)
    result = top_k_accuracy(perfect, candidates, truth)
    assert result.top1 == 1.0 and result.top5 == 1.0
    assert result.score == 1.0

    # truth always ranked last
    worst = np.tile(np.arange(10, 0, -1), (10, 1))
    worst[np.arange(10), np.arange(10)] = -1
    result_worst = top_k_accuracy(worst, candidates, truth)
    assert result_worst.top5 == 0.0
    assert result_worst.score == 0.0


def test_top5_counts_a_hit_anywhere_in_the_top_five():
    candidates = np.array([f"p{i}" for i in range(10)])
    scores = np.zeros((1, 10))
    scores[0, 3] = 0.5  # truth is ranked 4th overall after the zeros tie-break
    scores[0, [0, 1, 2]] = [0.9, 0.8, 0.7]

    result = top_k_accuracy(scores, candidates, np.array(["p3"]))
    assert result.top1 == 0.0
    assert result.top5 == 1.0
    assert result.score == pytest.approx(RANK_WEIGHTS[3])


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
    assert result.by_query_size[5]["score"] == 1.0
    assert result.by_query_size[20]["top1"] == 0.0
    assert result.by_query_size[20]["score"] == pytest.approx(RANK_WEIGHTS[1])
    assert result.score == pytest.approx((1.0 + RANK_WEIGHTS[1]) / 2)
    assert "Score" in str(result)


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


def test_random_baseline_follows_the_candidate_pool():
    candidates = np.array([f"p{i}" for i in range(400)])
    full = top_k_accuracy(np.zeros((1, 400)), candidates, np.array(["p0"]))
    assert full.random_topk == RANDOM_TOP5
    assert "random Top-5 = 1.25%" in str(full)
    assert "Score" in str(full)

    small = top_k_accuracy(np.zeros((1, 20)), candidates[:20], np.array(["p0"]))
    assert small.random_topk == pytest.approx(0.25)
    assert "random Top-5 = 25.00%" in str(small)


def test_accuracy_by_group_reports_the_group_baseline_not_the_protocol_one():
    candidates = np.array([f"d{i}" for i in range(4)] + [f"b{i}" for i in range(6)])
    groups = np.array(["D"] * 4 + ["B"] * 6)
    scores = np.zeros((2, 10))
    results = accuracy_by_group(
        scores, candidates, np.array(["d0", "b0"]), groups, np.array(["D", "B"])
    )

    # 4 candidates cannot support a Top-5, so the cutoff drops and says so
    assert results["D"].k == 4 and results["D"].n_candidates == 4
    assert results["D"].top5 == 1.0  # every candidate is returned, by construction
    assert "Top-4 100.00%" in str(results["D"])
    assert "random Top-4 = 100.00%" in str(results["D"])

    assert results["B"].k == 5 and results["B"].n_candidates == 6
    assert results["B"].random_topk == pytest.approx(5 / 6)


def test_accuracy_by_group_restricts_candidates_and_questions():
    candidates = np.array(["d0", "d1", "b0"])
    scores = np.array([[0.1, 0.9, 0.0], [0.0, 0.1, 0.9]])
    truth = np.array(["d1", "b0"])
    results = accuracy_by_group(
        scores,
        candidates,
        truth,
        np.array(["D", "D", "B"]),
        np.array(["D", "B"]),
    )

    assert set(results) == {"D", "B"}
    assert results["D"].top1 == 1.0
    assert results["B"].top1 == 1.0


def test_colour_group_names_the_seats():
    from gowho.evaluate import colour_group

    assert colour_group(["B"]) == "black"
    assert colour_group(["W", "W"]) == "white"
    assert colour_group(["B", "w"]) == "mixed"
    with pytest.raises(ValueError, match="unexpected colours"):
        colour_group(["X"])


def test_score_table_breaks_the_score_down_by_colour_and_size():
    from gowho.evaluate import score_table

    candidates = np.array(["a", "b", "c"])
    scores = np.array(
        [
            [3.0, 2.0, 1.0],  # truth a, rank 1
            [3.0, 2.0, 1.0],  # truth b, rank 2
            [3.0, 2.0, 1.0],  # truth c, rank 3
            [1.0, 3.0, 2.0],  # truth b, rank 1
        ]
    )
    truth = np.array(["a", "b", "c", "b"])
    sizes = np.array([1, 1, 2, 2])
    groups = np.array(["black", "white", "mixed", "black"])
    table = score_table(scores, candidates, truth, sizes, groups)

    assert list(table.index) == ["black", "white", "mixed", "all"]
    assert list(table.columns) == ["1", "2", "all"]
    assert table.loc["black", "1"] == pytest.approx(1.0)
    assert table.loc["white", "1"] == pytest.approx(np.exp(-1))
    assert table.loc["mixed", "2"] == pytest.approx(np.exp(-2))
    assert np.isnan(table.loc["mixed", "1"])
    assert table.loc["all", "all"] == pytest.approx((2 + np.exp(-1) + np.exp(-2)) / 4)
    top1 = score_table(scores, candidates, truth, sizes, groups, metric="top1")
    assert top1.loc["all", "all"] == pytest.approx(0.5)
