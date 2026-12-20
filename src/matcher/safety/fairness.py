"""Four-fifths (80%) adverse-impact check on shortlist rates per group."""
from __future__ import annotations

import math
from numbers import Real
from typing import Iterable, Mapping

FOUR_FIFTHS = 0.8


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def evaluate_fairness(records: Iterable[Mapping[str, object]] | None, threshold: float) -> dict:
    """records: dicts {"group": str, "score": number}. A record is shortlisted when score >= threshold.

    Returns selection_rates (per group, 3 dp), impact_ratio (min/max rate, 3 dp; 1.0 when nobody is
    shortlisted) and passes_four_fifths (impact_ratio >= 0.8). Malformed input raises ValueError
    instead of being skipped silently: a fairness audit must never hide bad data.
    """
    limit = _number(threshold, "threshold")
    totals: dict[str, int] = {}
    passed: dict[str, int] = {}
    for i, rec in enumerate(records or []):
        if not isinstance(rec, Mapping) or "group" not in rec or "score" not in rec:
            raise ValueError(f"record {i} must be a dict with 'group' and 'score'")
        group = str(rec["group"])
        totals[group] = totals.get(group, 0) + 1
        if _number(rec["score"], f"record {i} score") >= limit:
            passed[group] = passed.get(group, 0) + 1

    selection_rates = {g: round(passed.get(g, 0) / n, 3) for g, n in totals.items()}
    max_rate = max(selection_rates.values(), default=0.0)
    min_rate = min(selection_rates.values(), default=0.0)
    impact_ratio = round(min_rate / max_rate, 3) if max_rate > 0 else 1.0
    return {"selection_rates": selection_rates, "impact_ratio": impact_ratio,
            "passes_four_fifths": impact_ratio >= FOUR_FIFTHS}
