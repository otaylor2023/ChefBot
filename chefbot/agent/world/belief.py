"""How sure the agent is that a map object is where the map has it.

Every object entry on the WorldMap carries where the belief came from (its
source), when it was last confirmed (seen there, or put there by you) in run
time, and how many looks at that spot missed it. Its confidence is computed
from those on demand, so it decays by itself:

    confidence = base(source) * decay(age) * MISS ** misses

    base      you put it there 1.0, seen there 0.95, a prior map 0.8 (the env's map,
              or a remembered map from a past run, discounted again by PRIOR), told 0.6
    decay     halves every HALF_LIFE_S for things on open surfaces, every
              HALF_LIFE_CLOSED_S for things in a closed fridge, cabinet or drawer
              (nobody moves those as often); never below FLOOR, so time alone does not
              lose an object, only looking and not finding it does
    misses    a detect that should have seen it there and did not: x MISS each

Bands, for people and the prompt: sure (>= SURE), probably (>= MAYBE), maybe
(>= LOST), lost (below LOST: not where the map has it). Fixtures are always sure.
No model calls, no ground truth.
"""

from __future__ import annotations

from chefbot.agent.world.kitchen import MAP, SEEN, TOLD, YOU

BASE = {YOU: 1.0, SEEN: 0.95, MAP: 0.8, TOLD: 0.6}
HALF_LIFE_S = 1800.0  # 30 min on an open counter, table or burner
HALF_LIFE_CLOSED_S = 3600.0  # 60 min inside a closed fridge, cabinet, drawer
FLOOR = 0.3  # decay never takes more than this off: only misses lose an object
MISS = 0.35  # each look at its spot that should have seen it and did not
PRIOR = 0.85  # a remembered map from a past run: the kitchen may have changed since

SURE, MAYBE, LOST = 0.75, 0.4, 0.15
DROP = 0.05  # below this a remembered entry is not saved for the next run

SOURCES = {YOU: "you put it there", SEEN: "seen there", MAP: "from the map", TOLD: "told"}


def confidence(entry, now: float, closed: bool = False) -> float:
    """How sure the agent is that `entry` (a MapEntry) is where the map has it, at run time `now`.
    closed: the fixture holding it is a closed container (decays slower)."""
    if entry.kind != "object":
        return 1.0
    base = entry.conf if entry.conf is not None else BASE.get(entry.source, BASE[MAP])
    age = max(0.0, now - (entry.seen_t or 0.0))
    half = HALF_LIFE_CLOSED_S if closed else HALF_LIFE_S
    decay = max(FLOOR, 0.5 ** (age / half))
    return base * decay * MISS**entry.misses


def band(conf: float) -> str:
    if conf >= SURE:
        return "sure"
    if conf >= MAYBE:
        return "probably"
    if conf >= LOST:
        return "maybe"
    return "lost"
