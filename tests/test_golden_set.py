import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from matcher.ranking.evaluate import DEFAULT_GOLDEN_DIR

G = DEFAULT_GOLDEN_DIR


def rows(name):
    return [json.loads(l) for l in (G / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def test_manifest_hashes_match_files():
    lines = (G / "MANIFEST.sha256").read_text().strip().splitlines()
    assert len(lines) == 6
    for line in lines:
        digest, name = line.split("  ")
        assert hashlib.sha256((G / name).read_bytes()).hexdigest() == digest, f"{name} changed - bump to golden_v2"


def test_sizes_and_split():
    dev, hold = rows("pairs_dev.jsonl"), rows("pairs_holdout.jsonl")
    assert (len(dev), len(hold)) == (72, 48)


def test_no_job_or_candidate_crosses_the_split():
    dev, hold = rows("pairs_dev.jsonl"), rows("pairs_holdout.jsonl")
    assert not {p["job_id"] for p in dev} & {p["job_id"] for p in hold}
    assert not {p["candidate_id"] for p in dev} & {p["candidate_id"] for p in hold}


def test_label_mix_and_slice_requirements():
    labels = rows("labels_dev.jsonl") + rows("labels_holdout.jsonl")
    assert dict(Counter(l["label"] for l in labels)) == {0: 36, 1: 30, 2: 30, 3: 24}
    sl = [l["slices"] for l in labels]
    assert sum(s["hard_negative"] for s in sl) >= 0.20 * len(sl)
    assert sum(s["sparse"] for s in sl) >= 30
    assert sum(s["resume_length"] == "short" for s in sl) >= 30
    assert sum(s["resume_length"] == "long" for s in sl) >= 30
    assert {s["family"] for s in sl} == {"backend", "aiml", "frontend", "data"}


def test_hybrid_beats_keyword_baseline_on_dev_and_holdout(eval_results):
    res = eval_results
    base, hyb = res["Baseline (keyword overlap)"], res["Hybrid matcher"]
    for split in ("dev", "holdout"):
        assert hyb[split]["ndcg@10"] > base[split]["ndcg@10"]
        assert hyb[split]["precision@5"] >= base[split]["precision@5"]
