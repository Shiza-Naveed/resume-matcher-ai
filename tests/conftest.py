"""Shared, offline fixtures: the frozen Golden Set and a matcher fitted on dev data only."""
import logging

import pytest

from matcher.ranking.evaluate import job_spec, load_golden, run
from matcher.ranking.hybrid_matcher import HybridMatcher


@pytest.fixture(scope="session")
def golden():
    return load_golden()


@pytest.fixture(scope="session")
def all_pairs(golden):
    return sorted(golden["dev"] + golden["holdout"], key=lambda p: p["pair_id"])


@pytest.fixture(scope="session")
def matcher(golden):
    corpus = [p["resume_text"] for p in golden["dev"]] + [job_spec(j).text for j in golden["jobs"].values()]
    return HybridMatcher().fit(corpus)


@pytest.fixture(scope="session")
def jobs(golden):
    return {jid: job_spec(j) for jid, j in golden["jobs"].items()}


@pytest.fixture(scope="session")
def eval_results():
    return run()


@pytest.fixture(autouse=True)
def _quiet_safety_logs():
    """Hundreds of intentional attack strings would otherwise flood pytest's log capture and slow the suite.
    Tests that assert on logs use caplog.at_level(...), which overrides this."""
    logger = logging.getLogger("matcher.safety")
    logger.setLevel(logging.ERROR)
    yield
    logger.setLevel(logging.NOTSET)
