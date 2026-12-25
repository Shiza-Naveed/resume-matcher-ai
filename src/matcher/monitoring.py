"""Drift and health metrics behind the three production alerts (thresholds live in config/monitoring_config.json)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from matcher.taxonomy.normalizer import SkillNormalizer, get_default_normalizer

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "monitoring_config.json"
_EPS = 1e-4


def load_alert_config(path: str | Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["alerts"]


def population_stability_index(baseline: Sequence[float], current: Sequence[float], bins: int = 10) -> float:
    """PSI between two score samples on equal-width bins over [0, 100]. <0.10 stable, 0.10-0.20 watch, >0.20 shifted."""
    if not baseline or not current:
        raise ValueError("both samples must be non-empty")
    width = 100.0 / bins

    def shares(values: Sequence[float]) -> list[float]:
        counts = [0] * bins
        for v in values:
            counts[min(int(max(0.0, min(100.0, float(v))) / width), bins - 1)] += 1
        return [max(c / len(values), _EPS) for c in counts]

    expected, actual = shares(baseline), shares(current)
    return sum((a - e) * math.log(a / e) for e, a in zip(expected, actual))


def unknown_skill_rate(skills: Iterable[str], normalizer: SkillNormalizer | None = None) -> float:
    """Share of requested skill strings that map to no canonical taxonomy entry (0.0 for no input)."""
    norm = normalizer or get_default_normalizer()
    items = [s for s in skills if isinstance(s, str) and s.strip()]
    return sum(1 for s in items if norm.normalize_skill(s) is None) / len(items) if items else 0.0


@dataclass(frozen=True)
class Alert:
    name: str
    value: float
    threshold: float
    firing: bool
    severity: str


def evaluate_alerts(unknown_rate: float, score_psi: float, p95_latency_ms: float,
                    config: dict | None = None) -> list[Alert]:
    cfg = config or load_alert_config()
    values = {"unknown_skill_rate": unknown_rate, "score_psi": score_psi, "p95_latency_ms": p95_latency_ms}
    return [Alert(name, v, cfg[name]["threshold"], v > cfg[name]["threshold"], cfg[name]["severity"])
            for name, v in values.items()]  # strictly greater than the threshold fires
