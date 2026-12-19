"""API limits and title->seniority map, loaded from ``config/api_config.json`` (no magic numbers)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_API_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "api_config.json"


@dataclass(frozen=True)
class ApiSettings:
    max_skills: int
    max_skill_chars: int
    max_text_bytes: int
    max_title_chars: int
    max_years_exp: float
    max_body_bytes: int
    title_min_years: dict[str, float]

    @classmethod
    def load(cls, path: str | Path = DEFAULT_API_CONFIG_PATH) -> "ApiSettings":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        lim = raw["limits"]
        s = cls(int(lim["max_skills"]), int(lim["max_skill_chars"]), int(lim["max_text_bytes"]),
                int(lim["max_title_chars"]), float(lim["max_years_exp"]), int(lim["max_body_bytes"]),
                {k.lower(): float(v) for k, v in raw["title_min_years"].items()})
        if min(s.max_skills, s.max_skill_chars, s.max_text_bytes, s.max_title_chars, s.max_body_bytes) <= 0:
            raise ValueError("api limits must be positive")
        return s

    def infer_min_years(self, job_title: str) -> float:
        """'Junior AI Engineer' -> 1, 'Senior Backend Engineer' -> 5, no seniority word -> 0."""
        words = re.findall(r"[a-z]+", job_title.lower())
        return max((self.title_min_years[w] for w in words if w in self.title_min_years), default=0.0)


SETTINGS = ApiSettings.load()
