# feat: Week 2 skill normalizer + taxonomy

## What
- `data/taxonomy.json`: 94 canonical skills / 165 aliases (ML, Data, Backend, Frontend, DevOps)
- `src/matcher/taxonomy/normalizer.py`: `extract_skills(text) -> {"canonical_skills", "matched_aliases"}`
  - custom lookarounds instead of `\b`, so `C++`, `C#`, `.NET`, `Node.js` match cleanly
  - short ambiguous aliases (`Go`, `R`, `C`, `ML`, `Swift`) only match capitalised and not in `R&D` / `Go-to-market`
  - longest match wins (`React Native` beats `React`); taxonomy validated on load (no alias conflicts)
- `tests/test_normalizer.py`: 31 tests (punctuation skills, duplicates, empty input, false-positive traps)

## How to verify
    pip install -r requirements.txt
    pytest -q

## pytest summary
    38 passed  (7 Week 1 + 31 Week 2)
