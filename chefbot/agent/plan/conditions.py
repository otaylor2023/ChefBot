"""Grounded done_when: a step's condition in the words the world reports, checked by code before and during a run.

A recipe says "until the tomato is soft"; the world only reports `tomato: cook state = cooked (2:52 of heat)`. A
done_when copied from the recipe can never be confirmed by the judge (2026-11-19: "soft" refused 9 times while the
burner stayed on, and the tomato burnt). A grounded done_when is written in the observer's own relations, so:

- before the run, `validate` says whether every object and state it names exists in this kitchen (the planner's
  check_plan refuses a plan that fails, and says what is allowed);
- during the run, `evaluate` decides it from the observer's lines with no LLM: the same state always gets the same
  verdict. A condition that does not parse is left to the LLM judge, as before (hand-written jobs, add_step).

The format: clauses joined by "; ", each one an observer line's shape, optionally negated with "not ":

    tomato: inside pan                  a place: on <place> / inside <place>, or held
    egg: cook state = set               a cook stage this food goes through (Vocabulary.stages)
    tomato: heat >= 2:00                seconds of heat so far, >= or <= (m:ss, or 90s)
    tomato: stir-fried                  textures: stir-fried, scrambled, beaten
    fridge: closed                      doors: open / closed
    burner_1: on                        burners and appliances: on / off
    every burner: off                   every burner (or: any burner: on)
    held: nothing                       what the robot holds: held: <thing> / held: nothing

    done_when: "tomato: inside pan; tomato: cook state = cooked"
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from chefbot import library
from chefbot.agent.check.checker import CheckResult
from chefbot.agent.world.map import label_of

SPOILED = tuple(library.load().kitchen("symbolic").spoiled)  # the library's spoiled cook stages
TEXTURES = ("stir-fried", "scrambled", "beaten")
FORMAT = ('done_when must be clauses in the kitchen\'s own words, joined by "; " (e.g. "tomato: inside pan; '
          'tomato: cook state = cooked"): <thing>: on <place> | inside <place> | held; <food>: cook state = <stage>; '
          "<food>: heat >= m:ss (or <=); <food>: stir-fried | scrambled | beaten; <door>: open | closed; "
          "<burner or appliance>: on | off; every burner: off; any burner: on; held: <thing> | nothing; "
          'any clause may start with "not ".')


# ---------------------------------------------------------------- parsing a condition
@dataclass(frozen=True)
class Clause:
    subject: str        # a name, "held", "every burner", "any burner"
    kind: str           # place | held | door | power | stage | heat | texture | holding
    value: str = ""     # the place, open/closed, on/off, the stage, the texture, the held thing
    op: str = ""        # heat: ">=" or "<="
    seconds: float = 0.0
    negated: bool = False
    text: str = ""

    def __str__(self) -> str:
        return self.text


def _seconds(text: str) -> float | None:
    text = text.strip().lower()
    if m := re.fullmatch(r"(\d+):(\d{1,2})", text):
        return int(m.group(1)) * 60 + int(m.group(2))
    if m := re.fullmatch(r"(\d+(?:\.\d+)?)\s*(s|sec|seconds?)", text):
        return float(m.group(1))
    if m := re.fullmatch(r"(\d+(?:\.\d+)?)\s*(m|min|minutes?)", text):
        return float(m.group(1)) * 60
    return None


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def parse_clause(text: str) -> Clause | None:
    raw = text.strip().rstrip(".")
    negated = raw.lower().startswith("not ")
    body = raw[4:].strip() if negated else raw
    if ":" not in body:
        return None
    subject, pred = (x.strip() for x in body.split(":", 1))
    subject, low = subject.lower(), pred.lower()
    if not subject or not low:
        return None
    mk = lambda kind, value="", **kw: Clause(subject, kind, value, negated=negated, text=raw, **kw)  # noqa: E731
    if subject == "held":
        return mk("holding", low)
    if m := re.fullmatch(r"(on|inside|in)\s+(?:the\s+)?([\w ]+)", low):
        return mk("place", f"{'inside' if m.group(1) != 'on' else 'on'} {m.group(2).strip()}")
    if low == "held":
        return mk("held")
    if low in ("open", "closed"):
        return mk("door", low)
    if low in ("on", "off"):
        return mk("power", low)
    if m := re.fullmatch(r"cook state\s*=\s*([\w ]+)", low):
        return mk("stage", m.group(1).strip())
    if m := re.fullmatch(r"heat\s*(>=|<=)\s*(.+)", low):
        s = _seconds(m.group(2))
        return None if s is None else mk("heat", op=m.group(1), seconds=s)
    if low in TEXTURES:
        return mk("texture", low)
    return None


def parse_condition(text: str) -> list[Clause] | None:
    """The clauses, or None if any part is not in the grounded format (then the LLM judge decides it)."""
    parts = [p for p in re.split(r";|\n", text or "") if p.strip()]
    if not parts:
        return None
    clauses = [parse_clause(p) for p in parts]
    return None if any(c is None for c in clauses) else clauses


# ---------------------------------------------------------------- the world's state, from the observer's lines
@dataclass
class State:
    held: str | None = None
    where: dict[str, str] = field(default_factory=dict)        # name -> "on counter_1" / "inside pan" / "held"
    doors: dict[str, str] = field(default_factory=dict)        # name -> open / closed
    power: dict[str, str] = field(default_factory=dict)        # name -> on / off
    stage: dict[str, str] = field(default_factory=dict)
    heat: dict[str, float] = field(default_factory=dict)
    textures: dict[str, set] = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)

    @classmethod
    def from_lines(cls, lines: list[str]) -> "State":
        s = cls(lines=list(lines))
        for line in lines:
            if ":" not in line:
                continue
            name, rest = (x.strip() for x in line.split(":", 1))
            if name == "held":
                s.held = None if rest == "nothing" else rest
                continue
            if rest.startswith("held"):
                s.where[name] = "held"
            elif m := re.match(r"(inside|on) (\S+)$", rest):
                s.where[name] = f"{m.group(1)} {m.group(2)}"
            elif rest in ("open", "closed"):
                s.doors[name] = rest
            elif re.match(r"(on|off)( \(|$)", rest):
                s.power[name] = rest.split()[0]
            elif m := re.match(r"cook state = (\w+)(?: \((\d+):(\d+) of heat\))?", rest):
                s.stage[name] = m.group(1)
                if m.group(2):
                    s.heat[name] = int(m.group(2)) * 60 + int(m.group(3))
            else:  # a texture line, or its absence ("not stirred while cooking", "not beaten"): known, but not yet
                textures = s.textures.setdefault(name, set()) if re.match(r"(not |set in one piece)", rest) or any(
                    rest.startswith(t) for t in TEXTURES) else None
                for t in TEXTURES:
                    if textures is not None and rest.startswith(t):
                        textures.add(t)
        return s


def _names(subject: str, keys) -> list[str]:
    """The world's names a condition's subject means: the name itself, or every one with that label (egg -> egg_2)."""
    subject = subject.replace(" ", "_")
    exact = [k for k in keys if k == subject]
    same = exact or [k for k in keys if label_of(k).replace(" ", "_") == subject]
    # an egg cracked into a bowl is renamed cracked_egg_1: it is still the egg the plan means
    return same or [k for k in keys if label_of(k).replace(" ", "_") == f"cracked_{subject}"]


def _place_matches(want: str, have: str) -> bool:
    rel, _, place = want.partition(" ")
    hrel, _, hplace = have.partition(" ")
    return rel == hrel and (hplace == place.replace(" ", "_") or label_of(hplace) == place)


def _holds(c: Clause, s: State) -> tuple[bool, str]:
    """(whether the clause holds, the state it was judged on)."""
    if c.kind == "holding":
        ok = (s.held is None) if c.value == "nothing" else (s.held is not None and (s.held == c.value.replace(" ", "_") or label_of(s.held) == c.value))
        return ok, f"held: {s.held or 'nothing'}"
    if c.subject in ("every burner", "any burner"):
        burners = {k: v for k, v in s.power.items() if k.startswith("burner")}
        if not burners:
            return False, "no burner in the state"
        hits = [v == c.value for v in burners.values()]
        ok = all(hits) if c.subject == "every burner" else any(hits)
        return ok, ", ".join(f"{k}: {v}" for k, v in sorted(burners.items()))
    table = {"place": s.where, "held": s.where, "door": s.doors, "power": s.power, "stage": s.stage,
             "heat": s.heat, "texture": s.textures}[c.kind]
    names = _names(c.subject, table)
    if not names:
        return False, f"nothing called {c.subject} reports {c.kind}"
    for n in names:
        v = table[n]
        if c.kind == "place":
            ok = _place_matches(c.value, v)
        elif c.kind == "held":
            ok = v == "held"
        elif c.kind == "heat":
            ok = v >= c.seconds if c.op == ">=" else v <= c.seconds
            v = f"{_clock(v)} of heat"
        elif c.kind == "texture":
            ok = c.value in v
            v = ", ".join(sorted(v)) or "no texture yet"
        else:
            ok = v == c.value
        if ok:
            return True, f"{n}: {v}"
    n = names[0]
    shown = f"{_clock(table[n])} of heat" if c.kind == "heat" else ((", ".join(sorted(table[n])) or "no texture yet") if c.kind == "texture" else table[n])
    return False, f"{n}: {shown}"


def evaluate(clauses: list[Clause], lines: list[str]) -> CheckResult:
    s = State.from_lines(lines)
    failed, seen = [], []
    for c in clauses:
        ok, shown = _holds(c, s)
        ok = ok != c.negated
        seen.append(f"{c} ({shown})")
        if not ok:
            failed.append(f"{c}: the state has {shown}")
    if failed:
        return CheckResult(False, "not yet: " + "; ".join(failed), raw="grounded")
    return CheckResult(True, "holds: " + "; ".join(seen), raw="grounded")


class GroundedChecker:
    """A grounded done_when is decided by code from the observer's lines; anything else goes to `fallback` (the LLM
    judge). Same interface as StateChecker."""

    def __init__(self, fallback):
        self.fallback = fallback

    def check(self, condition: str, observation) -> CheckResult:
        clauses = parse_condition(condition)
        if clauses is None or observation is None or not getattr(observation, "text", None):
            return self.fallback.check(condition, observation)
        return evaluate(clauses, observation.text.splitlines())


# ---------------------------------------------------------------- what this kitchen can report (before the run)
@dataclass
class Vocabulary:
    """The objects and places the robot knows, and the cook stages each food goes through with their times."""

    names: set[str]                          # map names (objects, fixtures, burners)
    cooking: dict[str, tuple]                # food -> ((stage, seconds of heat), ...) in order (Timing.cooking)
    foods: list[str] = field(default_factory=list)

    @classmethod
    def build(cls, world_map, timing) -> "Vocabulary":
        names = {e.name for e in world_map.list()}
        foods = sorted({label_of(n) for n in names if label_of(n) in timing.cooking and label_of(n) != "default"})
        return cls(names, dict(timing.cooking), foods)

    def known(self, name: str) -> bool:
        name = name.replace(" ", "_")
        return name in self.names or any(label_of(n).replace(" ", "_") == name for n in self.names)

    def stages(self, food: str) -> list[str]:
        return ["raw"] + [s for s, _ in self.cooking.get(label_of(food), self.cooking.get("default", ()))]

    def stage_text(self, food: str) -> str:
        steps = self.cooking.get(label_of(food), self.cooking.get("default", ()))
        return ", ".join(f"{s} after {_clock(t)}" for s, t in steps) + " of heat"

    def text(self) -> str:
        """For the planner: how to write a done_when here, and when each food in the kitchen is done."""
        lines = [FORMAT, "", "Foods in this kitchen, by seconds of heat on a lit burner (only these stages exist; there"
                 " is no 'soft', 'golden' or 'thick'):"]
        lines += [f"- {f}: raw, then {self.stage_text(f)}" for f in self.foods] or ["- (none on the map)"]
        lines += ["", "A recipe cue the kitchen can't report (soft, reduced, golden, fragrant) becomes the stage or the"
                  " heat time it means; keep the cue itself in the hint.",
                  "",
                  "TIMING. Food keeps heating as long as its burner is on, whatever the robot is doing. Two foods in one"
                  " pan: the first keeps heating while the second cooks, so the second must go in before the first's heat"
                  " reaches (the first's spoil time minus the second's done time, minus 30 s to spare). Give the step that adds"
                  " the second food that limit as its deadline (\"deadline\": \"tomato: heat >= 2:30\"), and get every ingredient out and"
                  " within reach, and crack and beat what needs it, before the heat goes on: the step that turns the burner on"
                  " depends on the fetching and preparing steps."
                  " A deadline is watched during the run and the executor is warned before it passes.",
                  "",
                  "An egg cracked with the egg cracker is renamed (cracked_egg_1); \"egg: inside bowl\" still means it."
                  " Only heat changes food here: soaking, resting, marinating or chilling changes nothing the kitchen"
                  " reports, so leave those waits out of the plan."]
        return "\n".join(lines)


def validate(condition: str, vocab: Vocabulary, avoid: bool = False) -> list[str]:
    """What is wrong with a done_when for this kitchen (empty: it can be checked). avoid: the condition is something to
    stay clear of (a step's deadline), so naming a spoiled stage or a heat past it is the point, not a mistake."""
    clauses = parse_condition(condition)
    if clauses is None:
        bad = [p.strip() for p in re.split(r";|\n", condition or "") if p.strip() and parse_clause(p) is None]
        return [f"not in the kitchen's words: {', '.join(repr(b) for b in bad) or repr(condition)}. {FORMAT}"]
    problems = []
    for c in clauses:
        if c.subject not in ("held", "every burner", "any burner") and not vocab.known(c.subject):
            problems.append(f"{c}: no {c.subject!r} in this kitchen")
        if c.kind in ("place",):
            place = c.value.split(" ", 1)[1]
            if not vocab.known(place):
                problems.append(f"{c}: no {place!r} in this kitchen")
        if c.kind == "holding" and c.value != "nothing" and not vocab.known(c.value):
            problems.append(f"{c}: no {c.value!r} in this kitchen")
        if c.kind == "stage":
            stages = vocab.stages(c.subject)
            if c.value not in stages:
                problems.append(f"{c}: a {label_of(c.subject)} has no stage {c.value!r} (its stages: {', '.join(stages)};"
                                f" {vocab.stage_text(c.subject)})")
            elif c.value in SPOILED and not c.negated and not avoid:
                problems.append(f"{c}: a step can't aim for {c.value} food")
        if c.kind == "heat" and c.op == ">=" and not avoid:
            spoil = next((t for s, t in vocab.cooking.get(label_of(c.subject), vocab.cooking.get("default", ()))
                          if s in SPOILED), None)
            if spoil is not None and c.seconds >= spoil:
                problems.append(f"{c}: a {label_of(c.subject)} is {vocab.stages(c.subject)[-1]} after {_clock(spoil)} of heat")
    return problems


# ---------------------------------------------------------------- deadlines, watched during the run
WARN_S = 45.0  # a heat deadline warns this many seconds of heat before it is reached


class DeadlineWatch:
    """A safety monitor for the event bus (EventBus.add_safety): every step that has a deadline and is not finished is
    checked against the observer's lines on each poll, by code. It warns once when a heat deadline is WARN_S away
    (`tomato: heat >= 3:00` warns at 2:15) and alarms once when the deadline is reached."""

    def __init__(self, plan_of, observe, finished=("done", "skipped", "failed")):
        self.plan_of, self.observe, self.finished = plan_of, observe, set(finished)
        self.sent: set[tuple[str, str, str]] = set()

    def __call__(self, now: float) -> list[tuple[str, dict]]:
        steps = [s for s in self.plan_of().steps if s.deadline and s.status not in self.finished]
        if not steps:
            return []
        obs = self.observe()
        lines = (getattr(obs, "text", "") or "").splitlines()
        if not lines:
            return []
        out = []
        for step in steps:
            clauses = parse_condition(step.deadline)
            if clauses is None:
                continue
            key = (step.id, step.deadline)
            result = evaluate(clauses, lines)
            if result.passed and key + ("passed",) not in self.sent:
                self.sent.add(key + ("passed",))
                out.append((f"DEADLINE PASSED for {step.id} ({step.goal}): {step.deadline} now holds"
                            f" ({result.reason.removeprefix('holds: ')}). Act now: turn the heat off or take the food out,"
                            f" then request_replan if the dish can't be finished as planned.",
                            {"step": step.id, "deadline": step.deadline, "passed": True}))
            elif not result.passed and key + ("warn",) not in self.sent:
                early = [Clause(c.subject, c.kind, c.value, c.op, max(0.0, c.seconds - WARN_S), c.negated, c.text)
                         if c.kind == "heat" and c.op == ">=" else c for c in clauses]
                if any(c.kind == "heat" for c in clauses) and evaluate(early, lines).passed:
                    self.sent.add(key + ("warn",))
                    out.append((f"DEADLINE SOON for {step.id} ({step.goal}): {step.deadline} in under"
                                f" {int(WARN_S)} s of heat. Finish this step first, or turn the heat off until you can.",
                                {"step": step.id, "deadline": step.deadline, "passed": False}))
        return out


MARGIN_S = 30.0  # a deadline leaves this much heat to spare: the robot's moves take time, and a stage is reached just after


def _spoil_and_done(food: str, vocab: Vocabulary) -> tuple[float | None, float | None]:
    steps = vocab.cooking.get(label_of(food), vocab.cooking.get("default", ()))
    spoil = next((t for s, t in steps if s in SPOILED), None)
    done = [t for s, t in steps if s not in SPOILED]
    return spoil, (done[-1] if done else None)


def deadline_problems(done_when: str, deadline: str, vocab: Vocabulary) -> list[str]:
    """A step that puts food B into a pan where food A is cooking, with deadline "A: heat >= T": B still has to reach its
    done stage there, so T must leave A that long before it spoils, with MARGIN_S to spare. The planner's arithmetic
    is checked here, by code (2026-11-19: the egg went in at 2:58 of a 3:00 deadline and the tomato burnt at 6:00)."""
    dl, dw = parse_condition(deadline), parse_condition(done_when)
    if not dl or not dw:
        return []
    added = [c.subject for c in dw if c.kind == "place" and c.value.startswith("inside") and not c.negated
             and label_of(c.subject) in vocab.cooking]
    problems = []
    for c in dl:
        if c.kind != "heat" or c.op != ">=" or c.negated:
            continue
        spoil_a, _ = _spoil_and_done(c.subject, vocab)
        for b in added:
            if label_of(b) == label_of(c.subject):
                continue
            _, done_b = _spoil_and_done(b, vocab)
            if spoil_a is None or done_b is None:
                continue
            latest = spoil_a - done_b - MARGIN_S
            if latest <= 0:
                problems.append(f"{c}: the {label_of(b)} needs {_clock(done_b)} of heat but the {label_of(c.subject)} spoils"
                                f" after {_clock(spoil_a)}: they can't finish together in one pan")
            elif c.seconds > latest:
                problems.append(f"{c} is too late: the {label_of(b)} still needs {_clock(done_b)} of heat after it goes in,"
                                f" and the {label_of(c.subject)} spoils after {_clock(spoil_a)}; with {int(MARGIN_S)} s to spare"
                                f" the deadline is \"{c.subject}: heat >= {_clock(latest)}\"")
    return problems
