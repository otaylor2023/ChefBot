"""Grounded done_when (agent/plan/conditions.py): parsed, validated against the kitchen, decided by code."""

from chefbot.agent.check.checker import CheckResult
from chefbot.agent.plan.conditions import GroundedChecker, Vocabulary, evaluate, parse_condition, validate
from chefbot.agent.plan.planner import check_plan
from chefbot.agent.world.map import WorldMap
from chefbot.environments.symbolic.world import Timing

# The state the judge saw at check 3 of the burnt-tomato run (runs/2026-11-19_142439_uova_in_purgatorio_symbolic_s0)
STATE = """held: wooden_spoon
egg: inside fridge
pan: on burner_1
plate: on counter_1
tomato: inside pan
wooden_spoon: held, lowered into pan
burner_1: on (for 2:52)
burner_2: off
burner_3: off
burner_4: off
fridge: closed
microwave: closed
microwave: off
egg: cook state = raw (0:00 of heat)
tomato: cook state = cooked (2:52 of heat)
tomato: stir-fried (1:40 stirred while cooking)""".splitlines()


def vocab():
    m = WorldMap.from_dict({"fixtures": {n: {"location": [0, 0]} for n in
                                         ("fridge", "counter_1", "counter_2", "stove", "burner_1", "burner_2", "microwave")},
                            "objects": {n: {"location": [0, 0]} for n in ("tomato", "egg", "pan", "plate", "wooden_spoon")}})
    return Vocabulary.build(m, Timing.load())


def holds(cond):
    return evaluate(parse_condition(cond), STATE).passed


def test_the_tomato_that_burnt_would_have_passed_at_2_52():
    assert holds("tomato: inside pan; tomato: cook state = cooked")
    assert holds("tomato: heat >= 2:00") and not holds("tomato: heat >= 3:00")
    assert holds("tomato: heat <= 6:00") and holds("tomato: stir-fried")
    r = evaluate(parse_condition("tomato: cook state = cooked"), STATE)
    assert r.passed and "tomato: cooked" in r.reason


def test_places_doors_burners_and_holding():
    assert holds("pan: on burner")                      # a label matches any burner
    assert holds("pan: on burner_1") and not holds("pan: on burner_2")
    assert holds("egg: inside fridge") and holds("not egg: inside pan")
    assert holds("fridge: closed") and not holds("fridge: open")
    assert holds("any burner: on") and not holds("every burner: off")
    assert holds("burner_2: off") and holds("burner_1: on")
    assert holds("held: wooden_spoon") and holds("wooden spoon: held") and not holds("held: nothing")
    assert holds("microwave: off") and holds("microwave: closed")


def test_a_failure_says_what_the_state_has():
    r = evaluate(parse_condition("egg: inside pan; egg: cook state = set"), STATE)
    assert not r.passed
    assert "egg: inside pan: the state has egg: inside fridge" in r.reason
    assert "egg: cook state = set: the state has egg: raw" in r.reason


def test_recipe_words_do_not_parse_and_go_to_the_llm_judge():
    assert parse_condition("the tomato is soft and cooked") is None
    assert parse_condition("tomato: soft") is None
    calls = []

    class Fallback:
        def check(self, condition, obs):
            calls.append(condition)
            return CheckResult(False, "llm")

    obs = type("Obs", (), {"text": "\n".join(STATE)})()
    judge = GroundedChecker(Fallback())
    assert judge.check("tomato: cook state = cooked", obs).passed and calls == []
    assert judge.check("the egg is on the plate", obs).reason == "llm" and calls == ["the egg is on the plate"]


def test_validate_against_the_kitchen():
    v = vocab()
    assert validate("tomato: inside pan; tomato: cook state = cooked", v) == []
    assert validate("pan: on burner; every burner: off; fridge: closed; not egg: inside fridge", v) == []
    assert validate("egg: cook state = set; egg: heat <= 6:00", v) == []
    soft = validate("the tomato is soft and cooked", v)
    assert len(soft) == 1 and "not in the kitchen's words" in soft[0] and "cook state" in soft[0]
    bad = validate("egg: cook state = cooked", v)[0]            # an egg's stages: raw, cooking, set, overcooked
    assert "no stage 'cooked'" in bad and "set after 3:00" in bad
    assert "can't aim for burnt" in validate("tomato: cook state = burnt", v)[0]
    assert "burnt after 6:00" in validate("tomato: heat >= 7:00", v)[0]
    assert "no 'garlic'" in validate("garlic: inside pan", v)[0]
    assert "no 'wok'" in validate("tomato: inside wok", v)[0]


def test_the_vocabulary_tells_the_planner_each_food_s_times():
    text = vocab().text()
    assert "- tomato: raw, then warm after 0:15, cooked after 2:00, burnt after 6:00 of heat" in text
    assert "- egg: raw, then cooking after 0:15, set after 3:00, overcooked after 6:00 of heat" in text
    assert "no 'soft'" in text


def test_check_plan_refuses_an_ungrounded_done_when_only_with_a_vocabulary():
    steps = [{"id": "s1", "goal": "Cook the tomato until soft", "done_when": "the tomato is soft and cooked"}]
    assert check_plan("uova", steps) == []                       # as before: free text is the LLM judge's
    problems = check_plan("uova", steps, vocab=vocab())
    assert len(problems) == 1 and problems[0].startswith("s1: not in the kitchen's words")
    steps[0]["done_when"] = "tomato: inside pan; tomato: cook state = cooked"
    assert check_plan("uova", steps, vocab=vocab()) == []


def test_a_cracked_egg_is_still_the_egg():
    # frittata run (2026-11-20): the egg was cracked into the bowl, "egg: inside bowl" never held, the robot hunted for it
    from chefbot.agent.plan.conditions import evaluate, parse_condition
    lines = ["held: nothing", "cracked_egg_1: inside bowl", "bowl: on counter_1"]
    assert evaluate(parse_condition("egg: inside bowl"), lines).passed
    assert evaluate(parse_condition("not egg: inside fridge"), lines).passed
