import pytest

from matcher.ranking.baseline import keyword_overlap_score
from matcher.ranking.metrics import ndcg_at_k, precision_at_k


def test_precision_at_k_counts_labels_2_and_up():
    assert precision_at_k([3, 2, 1, 0, 2], 5) == pytest.approx(0.6)
    assert precision_at_k([0, 0], 5) == 0.0
    with pytest.raises(ValueError):
        precision_at_k([1], 0)


def test_ndcg_is_one_for_ideal_order_and_lower_for_bad_order():
    assert ndcg_at_k([3, 2, 1, 0], 10) == pytest.approx(1.0)
    assert ndcg_at_k([0, 1, 2, 3], 10) < 0.7


def test_ndcg_without_any_relevant_item_is_zero():
    assert ndcg_at_k([0, 0, 0], 10) == 0.0


def test_keyword_baseline_is_bounded_and_ignores_stop_words():
    assert keyword_overlap_score("", "python developer") == 0.0
    assert keyword_overlap_score("python developer", "python developer") == 1.0
    assert keyword_overlap_score("the python", "a python") == 1.0
