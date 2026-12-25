"""Hybrid, explainable resume-to-job scorer (CPU only, scikit-learn).

final_score = 100 * ( w_req  * mandatory_skill_coverage
                    + w_pref * preferred_skill_coverage
                    + w_text * tfidf_cosine(resume, job)
                    + w_exp  * experience_alignment )

Guardrail: if mandatory_skill_coverage < min_coverage, final_score is capped at max_score.
All weights / thresholds come from ``config/ranking_config.json`` (no magic numbers here).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer

from matcher.taxonomy.normalizer import SkillNormalizer, get_default_normalizer

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "ranking_config.json"
_WEIGHT_KEYS = ("mandatory_skill_coverage", "preferred_skill_coverage",
                "text_similarity_cosine", "experience_alignment")


@dataclass(frozen=True)
class RankingConfig:
    model_version: str
    weights: dict[str, float]
    cap_min_coverage: float
    cap_max_score: float
    tfidf: dict
    deterministic_version: str = "deterministic-v1.0"

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> "RankingConfig":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        weights = raw["weights"]
        missing = [k for k in _WEIGHT_KEYS if k not in weights]
        if missing:
            raise ValueError(f"config missing weights: {missing}")
        if any(weights[k] < 0 for k in _WEIGHT_KEYS):
            raise ValueError("weights must be non-negative")
        if abs(sum(weights[k] for k in _WEIGHT_KEYS) - 1.0) > 1e-6:
            raise ValueError("weights must sum to 1.0")
        cap = raw["mandatory_cap"]
        if not 0.0 <= cap["min_coverage"] <= 1.0 or not 0.0 <= cap["max_score"] <= 100.0:
            raise ValueError("mandatory_cap out of range")
        return cls(raw["model_version"], {k: float(weights[k]) for k in _WEIGHT_KEYS},
                   float(cap["min_coverage"]), float(cap["max_score"]), raw["tfidf"],
                   raw.get("deterministic_model_version", "deterministic-v1.0"))


    def deterministic(self) -> "RankingConfig":
        """Same rules with the learned text-similarity layer switched off; remaining weights renormalised to 1."""
        w = {**self.weights, "text_similarity_cosine": 0.0}
        total = sum(w.values())
        return RankingConfig(self.deterministic_version, {k: v / total for k, v in w.items()},
                             self.cap_min_coverage, self.cap_max_score, self.tfidf, self.deterministic_version)


@dataclass(frozen=True)
class JobSpec:
    title: str
    description: str
    required_skills: Sequence[str]
    preferred_skills: Sequence[str] = field(default_factory=tuple)
    min_years: float = 0.0

    @property
    def text(self) -> str:
        return f"{self.title}. {self.description}"


class HybridMatcher:
    def __init__(self, config: RankingConfig | None = None,
                 normalizer: SkillNormalizer | None = None) -> None:
        self.config = config or RankingConfig.load()
        self.normalizer = normalizer or get_default_normalizer()
        self._vectorizer: TfidfVectorizer | None = None
        self._job_vectors: dict[str, object] = {}

    # ---- text similarity -------------------------------------------------
    def _new_vectorizer(self) -> TfidfVectorizer:
        t = self.config.tfidf
        return TfidfVectorizer(sublinear_tf=t["sublinear_tf"],
                               ngram_range=tuple(t["ngram_range"]),
                               stop_words=t["stop_words"])

    def fit(self, corpus: Iterable[str]) -> "HybridMatcher":
        """Learn IDF from a corpus. Fit on tuning data only, never on a holdout set."""
        vec = self._new_vectorizer()
        vec.fit([c for c in corpus if c and c.strip()])
        self._vectorizer = vec
        self._job_vectors.clear()
        return self

    def text_similarity(self, resume_text: str, job_text: str) -> float:
        if not resume_text.strip() or not job_text.strip():
            return 0.0
        vec = self._vectorizer
        try:
            if vec is None:  # unfitted: fall back to fitting on this pair only
                vec = self._new_vectorizer().fit([resume_text, job_text])
            a = vec.transform([resume_text])
            b = self._job_vectors.get(job_text) if vec is self._vectorizer else None
            if b is None:
                b = vec.transform([job_text])
                if vec is self._vectorizer:
                    if len(self._job_vectors) >= 10_000:
                        self._job_vectors.clear()
                    self._job_vectors[job_text] = b
        except ValueError:  # empty vocabulary (e.g. only stop words)
            return 0.0
        return float(min(1.0, max(0.0, (a @ b.T).toarray()[0, 0])))

    # ---- helpers ---------------------------------------------------------
    def _canon(self, skills: Iterable[str]) -> set[str]:
        out = set()
        for s in skills or []:
            s = str(s).strip().lower()
            if s:
                out.add(self.normalizer.normalize_skill(s) or s)
        return out

    @staticmethod
    def _coverage(matched: set[str], wanted: set[str]) -> float:
        return len(matched) / len(wanted) if wanted else 1.0

    @staticmethod
    def experience_alignment(years_exp: float | None, min_years: float) -> float:
        """1.0 once the candidate meets the minimum; linear below it. Extra years never help."""
        if years_exp is None or min_years <= 0:
            return 1.0
        return max(0.0, min(1.0, float(years_exp) / float(min_years)))

    # ---- scoring ---------------------------------------------------------
    def score(self, resume_text: str, job: JobSpec, years_exp: float | None = None,
              candidate_skills: Iterable[str] | None = None) -> dict:
        cfg, w = self.config, self.config.weights
        resume_text = resume_text or ""
        have = (self._canon(candidate_skills) if candidate_skills is not None
                else set(self.normalizer.extract(resume_text).canonical_skills))
        req, pref = self._canon(job.required_skills), self._canon(job.preferred_skills)

        req_cov = self._coverage(have & req, req)
        pref_cov = self._coverage(have & pref, pref)
        sim = self.text_similarity(resume_text, job.text) if w["text_similarity_cosine"] > 0 else 0.0
        exp = self.experience_alignment(years_exp, job.min_years)

        parts = {
            "mandatory_skills": 100 * w["mandatory_skill_coverage"] * req_cov,
            "preferred_skills": 100 * w["preferred_skill_coverage"] * pref_cov,
            "text_similarity": 100 * w["text_similarity_cosine"] * sim,
            "experience": 100 * w["experience_alignment"] * exp,
        }
        raw = sum(parts.values())
        capped = req_cov < cfg.cap_min_coverage and raw > cfg.cap_max_score
        final = min(raw, cfg.cap_max_score) if req_cov < cfg.cap_min_coverage else raw
        final = max(0.0, min(100.0, final))
        breakdown = {k: round(v, 2) for k, v in parts.items()}
        breakdown["mandatory_cap_adjustment"] = round(final - raw, 2)
        warnings: list[str] = []
        if not have:  # no recognised skill at all (blank, emoji-only, non-English...): free credit is not evidence
            breakdown["mandatory_cap_adjustment"] = 0.0
            breakdown["no_evidence_adjustment"] = round(-raw, 2)
            final, capped, warnings = 0.0, False, ["no_recognized_skills"]

        return {
            "score": round(final, 2),
            "matched_required": sorted(have & req),
            "missing_required": sorted(req - have),
            "matched_preferred": sorted(have & pref),
            "missing_preferred": sorted(pref - have),
            "breakdown": breakdown,
            "components": {"mandatory_coverage": round(req_cov, 4),
                           "preferred_coverage": round(pref_cov, 4),
                           "text_similarity": round(sim, 4),
                           "experience_alignment": round(exp, 4)},
            "capped": bool(capped),
            "warnings": warnings,
            "model_version": cfg.model_version,
        }
