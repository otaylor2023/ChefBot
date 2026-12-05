"""Step deadlines (conditions.DeadlineWatch): a grounded "too late" condition, warned before and alarmed when reached."""

from types import SimpleNamespace

from chefbot.agent.plan.conditions import DeadlineWatch, validate
from chefbot.agent.plan.model import Plan, Step
from chefbot.agent.plan.planner import check_plan
from chefbot.tests.agent.test_conditions import vocab


def state(tomato_heat: str, egg_where: str = "inside fridge") -> SimpleNamespace:
    return SimpleNamespace(text=f"held: nothing\negg: {egg_where}\ntomato: inside pan\nburner_1: on (for {tomato_heat})\n"
                                f"tomato: cook state = cooked ({tomato_heat} of heat)")


def test_a_deadline_warns_once_then_alarms_once():
    plan = Plan("uova", [Step("s5", "Add the egg to the pan", "egg: inside pan", deadline="tomato: heat >= 3:00")])
    obs = {"now": state("2:00")}
    watch = DeadlineWatch(lambda: plan, lambda: obs["now"])
    assert watch(0) == []                                   # 2:00 of heat: a minute to go
    obs["now"] = state("2:20")
    (msg, data), = watch(1)                                 # 40 s left: warned
    assert msg.startswith("DEADLINE SOON for s5") and data == {"step": "s5", "deadline": "tomato: heat >= 3:00", "passed": False}
    assert watch(2) == []                                   # once
    obs["now"] = state("3:01")
    (msg, data), = watch(3)
    assert msg.startswith("DEADLINE PASSED for s5") and "tomato: 3:01 of heat" in msg and data["passed"]
    assert watch(4) == []


def test_a_finished_step_s_deadline_is_not_watched():
    plan = Plan("uova", [Step("s5", "Add the egg", "egg: inside pan", status="done", deadline="tomato: heat >= 3:00")])
    assert DeadlineWatch(lambda: plan, lambda: state("5:00"))(0) == []


def test_a_deadline_may_name_what_to_avoid_but_must_be_grounded():
    v = vocab()
    assert validate("tomato: cook state = burnt", v, avoid=True) == []
    assert validate("tomato: heat >= 6:00", v, avoid=True) == []
    steps = [{"id": "s5", "goal": "Add the egg", "done_when": "egg: inside pan", "deadline": "before the tomato is mushy"}]
    problems = check_plan("uova", steps, vocab=v)
    assert len(problems) == 1 and problems[0].startswith("s5: deadline: not in the kitchen's words")
    steps[0]["deadline"] = "tomato: heat >= 2:30"
    assert check_plan("uova", steps, vocab=v) == []


def test_code_checks_the_deadline_s_arithmetic_with_a_margin():
    # run 3 (2026-11-19): deadline 3:00, the egg went in at 2:58 and still needed 3:00; the tomato burnt at 6:00
    v = vocab()
    steps = [{"id": "s5", "goal": "Add the egg", "done_when": "egg: inside pan", "deadline": "tomato: heat >= 3:00"}]
    (problem,) = check_plan("uova", steps, vocab=v)
    assert "too late" in problem and 'the deadline is "tomato: heat >= 2:30"' in problem
    steps[0]["deadline"] = "tomato: heat >= 2:30"
    assert check_plan("uova", steps, vocab=v) == []
    # a sausage needs 4:00, a tomato burns at 6:00: in by 1:30
    from chefbot.agent.plan.conditions import deadline_problems
    assert 'heat >= 1:30"' in deadline_problems("sausage: inside pan", "tomato: heat >= 2:00", v)[0]
    assert deadline_problems("sausage: inside pan", "tomato: heat >= 1:30", v) == []


def test_the_planner_hears_how_to_set_a_deadline():
    text = vocab().text()
    assert "TIMING." in text and '"deadline": "tomato: heat >= 2:30"' in text


def test_a_plan_keeps_its_deadlines():
    raw = {"goal": "g", "steps": [{"id": "s1", "goal": "x", "done_when": "egg: inside pan", "deadline": "tomato: heat >= 3:00"}]}
    plan = Plan.from_dict(raw)
    assert plan.steps[0].deadline == "tomato: heat >= 3:00"
    assert Plan.from_dict(plan.to_dict()).steps[0].deadline == "tomato: heat >= 3:00"
