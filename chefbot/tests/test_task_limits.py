"""A job file cannot raise the LLM spend cap the caller set (scripts/run_agent.py task_limits)."""
import dataclasses

from chefbot.agent.config import LoopConfig
from chefbot.scripts.run_agent import task_limits


def test_a_job_can_raise_turns_but_not_the_cost_cap():
    cfg = dataclasses.replace(LoopConfig(), max_llm_cost_usd=2.0, max_turns=100)
    got = task_limits(cfg, {"limits": {"max_turns": 250, "max_llm_cost_usd": 5.0}})
    assert got == {"max_turns": 250, "max_llm_cost_usd": 2.0}
    assert task_limits(cfg, {"limits": {"max_llm_cost_usd": 1.0}})["max_llm_cost_usd"] == 1.0   # lowering is fine
    assert task_limits(cfg, {}) == {}
