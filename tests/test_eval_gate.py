"""Offline ranking-metric gate: fails the build if ranking quality regresses on the Golden Set."""
import math

import pytest

from matcher.ranking.evaluate import evaluate_split, job_spec
from matcher.ranking.hybrid_matcher import HybridMatcher, RankingConfig
from matcher.ranking.metrics import dcg_at_k, ndcg_at_k, precision_at_k

NDCG_AT_10_GATE = 0.80
PRECISION_AT_5_GATE = 0.75
HYBRID = "Hybrid matcher"
BASELINE = "Baseline (keyword overlap)"


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_ndcg_at_10_meets_gate(eval_results, split):
    ndcg_at_10 = eval_results[HYBRID][split]["ndcg@10"]
    assert ndcg_at_10 >= NDCG_AT_10_GATE, f"NDCG@10 {ndcg_at_10:.3f} < {NDCG_AT_10_GATE} on {split}"


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_precision_at_5_meets_gate(eval_results, split):
    precision_at_5 = eval_results[HYBRID][split]["precision@5"]
    assert precision_at_5 >= PRECISION_AT_5_GATE, f"P@5 {precision_at_5:.3f} < {PRECISION_AT_5_GATE} on {split}"


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_hybrid_is_not_worse_than_keyword_baseline(eval_results, split):
    assert eval_results[HYBRID][split]["ndcg@10"] >= eval_results[BASELINE][split]["ndcg@10"]
    assert eval_results[HYBRID][split]["precision@5"] >= eval_results[BASELINE][split]["precision@5"]


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_gate_can_fail_a_worst_first_ranking_is_rejected(golden, matcher, jobs, split):
    """Proves the gate has teeth: ranking best-last must fall far below both thresholds."""
    def worst_first(pair, job):
        return -matcher.score(pair["resume_text"], jobs[pair["job_id"]], pair["years_exp"])["score"]

    m = evaluate_split(golden[split], golden["jobs"], worst_first)
    assert m["ndcg@10"] < NDCG_AT_10_GATE and m["precision@5"] < PRECISION_AT_5_GATE


def test_gate_catches_a_weight_tweak_that_ignores_skills(golden, jobs):
    """A config that stops rewarding mandatory skills should trip the gate (silent regression)."""
    base = RankingConfig.load()
    broken = RankingConfig(base.model_version,
                           {"mandatory_skill_coverage": 0.0, "preferred_skill_coverage": 0.0,
                            "text_similarity_cosine": 0.9, "experience_alignment": 0.1},
                           base.cap_min_coverage, base.cap_max_score, base.tfidf)
    m = HybridMatcher(config=broken).fit([p["resume_text"] for p in golden["dev"]])
    scorer = lambda p, j: m.score(p["resume_text"], job_spec(j), p["years_exp"])["score"]
    res = evaluate_split(golden["holdout"], golden["jobs"], scorer)
    assert res["ndcg@10"] < NDCG_AT_10_GATE or res["precision@5"] < PRECISION_AT_5_GATE


# ---- metric formulas (DCG@K = sum((2**rel - 1) / log2(rank + 1))) ------------------
def test_dcg_matches_the_formula_by_hand():
    expected = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3) + 0
    assert dcg_at_k([3, 2, 0], 10) == pytest.approx(expected)


def test_ndcg_is_dcg_divided_by_ideal_dcg():
    labels = [1, 3, 2, 0]
    assert ndcg_at_k(labels, 10) == pytest.approx(dcg_at_k(labels, 10) / dcg_at_k([3, 2, 1, 0], 10))


def test_ndcg_cutoff_uses_the_global_ideal_ranking():
    # top-3 of the actual ranking is [3, 2, 1]; the ideal top-3 over ALL labels is [3, 3, 2]
    assert ndcg_at_k([3, 2, 1, 0, 3], 3) == pytest.approx(dcg_at_k([3, 2, 1], 3) / dcg_at_k([3, 3, 2], 3))
    assert ndcg_at_k([3, 3, 2, 1, 0], 3) == pytest.approx(1.0)


def test_precision_at_5_counts_labels_2_and_3_only():
    assert precision_at_k([3, 2, 1, 0, 1, 3], 5) == pytest.approx(0.4)
