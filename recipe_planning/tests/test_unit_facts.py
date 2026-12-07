"""Explicit per-item unit facts: conversions only through stated facts, never guessed."""
from recipe_agent.contracts import Quantity, UnitFact
from recipe_agent.quantities import compare, parse_quantity


def test_no_fact_no_conversion():
    v, why = compare(parse_quantity("20 g soy sauce"), parse_quantity("250 ml"), 1.0, "light soy sauce")
    assert v == "unknown" and "no conversion" in why


def test_stated_fact_converts_and_is_cited():
    f = [UnitFact(amount=15, unit="ml", equals=17, equals_unit="g", source="label")]
    v, why = compare(parse_quantity("20 g soy sauce"), parse_quantity("250 ml"), 1.0, "light soy sauce", f)
    assert v == "pass" and "15 ml = 17 g (label)" in why
    v, _ = compare(parse_quantity("400 g soy sauce"), parse_quantity("250 ml"), 1.0, "light soy sauce", f)
    assert v == "fail"


def test_count_size_fact_two_steps():
    f = [UnitFact(unit="clove", equals=5, equals_unit="g", source="weighed"),
         UnitFact(unit="g", equals=1.1, equals_unit="ml", source="weighed")]   # deliberately artificial
    v, why = compare(Quantity(amount=5.0, unit="ml", raw="1 tsp"), parse_quantity("3 cloves"), 1.0, "garlic", f)
    assert v == "pass" and "clove" in why and "1 g = 1.1 ml" in why
