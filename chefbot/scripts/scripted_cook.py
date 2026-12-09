"""Cook a job with a hand-written script of robot tool calls: no LLM, no planner, no judge. A free check that a
recipe can be done at all in a kitchen (its objects spawn, get picked, placed, heated, stirred, served), and that
the job's success rules pass on the end state.

    python -m chefbot.scripts.scripted_cook hot_dog --env robocasa --library chefbot
    python -m chefbot.scripts.scripted_cook --all --env robocasa --library chefbot --out runs/scripted
    python -m chefbot.scripts.scripted_cook --list

Each script is a list of macro steps (SCRIPTS below), expanded into the agent's own tools (go_to, detect, align,
pick_up, place, turn_on, lower_into, stir, lift_out, pour) through the same ToolRegistry the agent uses, with a
few retries where the agent would retry (an align or place that times out). Waiting skips sim time as the agent's
wait does (the clock's sleep, robot idle). Writes <out>/<job>_<env>_s<seed>/: result.json (every call, its result,
the end state, the success verdict, wall time) and the agent's run log files (run.jsonl, start.json, end.json, one
turn per tool call), so run_view / run_viewer read it like an agent run; with --video also video.mp4 and
video_marks.json (record_rollout.Recorder, as run_agent --video).

Macros:
  ("move", obj, dest)          pick obj up, carry it to dest (an object, a fixture name, or "burner": any burner
                               the arm can reach) and place it there
  ("burner", "on" | "off")     the burner the pan was put on
  ("wait_for", regex, max_s)   skip time in 10 s steps until a state line matches (cooking done), at most max_s
  ("stir", container, s)       with the held utensil: lower it into the container, stir s seconds, lift it out
  ("pick", obj) / ("put_down", where)
  ("door", fixture, "open" | "close")
  ("pour", container, dest)    pick up the container (unless held), carry it to dest and pour it out there
  ("crack", egg, vessel)       pick up the egg (unless held), stand in front of the vessel holding it, crack it in
  ("cut", food, style)         ABSTRACT (chefbot_abstract library): stand at the food, gripper empty, cut it
  ("add", item, amt, unit, into)  ABSTRACT: stand at the container, gripper empty, add a measured pantry item
  ("drain", pot[, into])       ABSTRACT: stand at the pot, gripper empty; into: tip the food in; none: lift it out, hold
  ("burner", "on" | "off", obj)  two burners: the burner obj was put on
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from chefbot import library

REPO = Path(__file__).resolve().parents[2]
JOBS = REPO / "chefbot" / "jobs"
_TRIES = 3

_FRY = lambda food, done, max_s: [  # noqa: E731  (pan on a burner, food in, burner on, wait, off, pour onto the plate)
    ("move", "pan", "burner"), *[("move", f, "pan") for f in food], ("burner", "on"),
    ("wait_for", done, max_s), ("burner", "off"), ("pour", "pan", "plate", tuple(food)),
]
_STIR_FRY = lambda food, done, max_s, dest: [  # noqa: E731
    ("move", "pan", "burner"), *[("move", f, "pan") for f in food], ("pick", "wooden_spoon"), ("burner", "on"),
    ("stir", "pan", 30), ("stir", "pan", 30), ("stir", "pan", 15), ("wait_for", done, max_s), ("burner", "off"),
    ("put_down", "counter"), ("pour", "pan", dest, tuple(food)),
]

def _SHRIMP_PASTA(shrimp_wait=True, drain=True, pan_off=True):  # noqa: N802
    return [
        ("move", "saucepan", "burner"), ("burner", "on", "saucepan"), ("move", "pan", "burner"),
        ("wait_for", r"saucepan: contains water .*boiling after", 420),
        ("add", "pasta", 250, "g", "saucepan"),                                 # track 1: pasta in (9:00 to done)
        ("burner", "on", "pan"),                                                # track 2: the sauce
        ("add", "olive oil", 44.36, "ml", "pan"), ("add", "garlic", 3, "clove", "pan"),
        ("add", "crushed red pepper", 1.23, "ml", "pan"),
        ("wait_for", r"pan: contains garlic .*fragrant after", 120),
        ("add", "crushed tomatoes", 400, "g", "pan"), ("add", "salt", 2.46, "ml", "pan"),
        ("pick", "wooden_spoon"), ("stir", "pan", 15), ("put_down", "counter"),
        ("wait_for", r"saucepan: contains pasta .*cooked after", 600),          # pasta first: lift it out, hold it
        *([("drain", "saucepan")] if drain else []), ("burner", "off", "saucepan"),
        ("wait_for", r"pan: contains crushed tomatoes .*simmered after", 480),
        ("add", "shrimp", 250, "g", "pan"),
        *([("wait_for", r"pan: contains shrimp .*cooked after", 240)] if shrimp_wait else []),
        *([("drain", "saucepan", "pan")] if drain else []),                     # the join: pasta into the sauce
        ("pick", "wooden_spoon"), ("stir", "pan", 60), ("put_down", "counter"),
        *([("burner", "off", "pan")] if pan_off else []),
        ("add", "basil leaves", 6, "count", "pan"), ("add", "parmesan", 30, "g", "pan"),
    ]


SCRIPTS: dict[str, list[tuple]] = {
    "fried_sausage": _FRY(["sausage"], r"sausage: cook state = cooked", 400),
    # In two batches in the one pan: the mushroom finds no clear spot in the pan beside the sausage (place:
    # unreachable), and a pour onto the plate needs none. The poured pan goes straight back on the burner.
    "salsiccia_e_funghi": _FRY(["sausage"], r"sausage: cook state = cooked", 400)
    + _FRY(["mushroom"], r"mushroom: cook state = cooked", 300),
    "web_salsiccia_e_funghi": _FRY(["sausage"], r"sausage: cook state = cooked", 400)
    + _FRY(["mushroom"], r"mushroom: cook state = cooked", 300),
    "seared_chicken": _FRY(["chicken_breast"], r"chicken_breast: cook state = cooked", 600),
    "web_patate_in_padella": _FRY(["potato"], r"potato: cook state = cooked", 900),
    "patate_in_padella": _STIR_FRY(["potato"], r"potato: cook state = cooked", 900, "plate"),
    # Two batches, as salsiccia e funghi: the second vegetable finds no clear spot in the pan beside the first.
    "roasted_vegetables": _STIR_FRY(["onion"], r"onion: cook state = cooked", 360, "bowl")
    + _STIR_FRY(["bell_pepper"], r"bell_pepper: cook state = cooked", 360, "bowl"),
    "hot_dog": [("move", "hotdog_bun", "plate"), *_FRY(["sausage"], r"sausage: cook state = cooked", 400)],
    # The crack tool (RoboCasa, chefbot library): holding the egg in front of the pan, cracked in, then stirred.
    "scrambled_egg": [
        ("move", "pan", "burner"), ("crack", "egg", "pan"), ("pick", "wooden_spoon"), ("burner", "on"),
        ("stir", "pan", 30), ("stir", "pan", 30), ("stir", "pan", 15), ("wait_for", r"egg: cook state = set", 200),
        ("burner", "off"), ("put_down", "counter"), ("pour", "pan", "plate", ("egg",)),
    ],
    # Frittata (the web recipe's job): cheese into the pan, the egg cracked in and whisked there with the burner off
    # (beaten, not scrambled), then cooked until the cheese is done and poured onto the plate. Not in a bowl: picking
    # up a bowl with food in it spills it, and the arm can't stow holding one (7 Dec 2026).
    "web_frittata": [
        ("move", "pan", "burner"), ("move", "cheese", "pan"), ("crack", "egg", "pan"), ("pick", "whisk"),
        ("stir", "pan", 35), ("put_down", "counter"), ("burner", "on"),
        ("wait_for", r"cheese: cook state = cooked", 300), ("burner", "off"), ("pour", "pan", "plate", ("egg", "cheese")),
    ],
    # Abstract cooking mode (chefbot_abstract library, environments/abstract_ops.py): the cut and the measured adds
    # are state only. The ui_abs_* jobs are the chat's conversions (recipe_ir/to_robocasa.py, abstract profile) of
    # the Recipe IR of Budget Bytes' Caramelized Onions, Love and Lemons' Tomato Salad and Budget Bytes' Scrambled
    # Eggs with Spinach and Feta (sim_integration/abstract_detail.py, 8 Dec 2026), saved under base names.
    "ui_abs_caramelized_onions": [
        ("cut", "onion", "slice"), ("move", "pan", "burner"), ("add", "olive oil", 4.93, "ml", "pan"),
        ("add", "butter", 4.93, "ml", "pan"), ("move", "onion", "pan"), ("burner", "on"),
        ("add", "salt", 0.82, "ml", "pan"), ("wait_for", r"onion: cook state = cooked", 360), ("burner", "off"),
        ("pour", "pan", "plate", ("onion",)),
    ],
    # Negative: every tool is called, but the fat and salt go onto the plate after the onion is served (raw on the
    # plate, not cooked in): the final check must fail on the dish state.
    "ui_abs_caramelized_onions_late_fat": [
        ("cut", "onion", "slice"), ("move", "pan", "burner"), ("move", "onion", "pan"), ("burner", "on"),
        ("wait_for", r"onion: cook state = cooked", 360), ("burner", "off"), ("pour", "pan", "plate", ("onion",)),
        ("add", "olive oil", 4.93, "ml", "plate"), ("add", "butter", 4.93, "ml", "plate"),
        ("add", "salt", 0.82, "ml", "plate"),
    ],
    # The salad is combined on the plate, not in the bowl and then arranged: a bowl with food in it spills when
    # carried (web_frittata). On a plate the pantry items count as mixed in (abstract_ops).
    "ui_abs_tomato_salad": [
        ("cut", "tomato", "wedge"), ("cut", "onion", "slice"), ("move", "tomato", "plate"), ("move", "onion", "plate"),
        ("add", "red wine vinegar", 5.54, "ml", "plate"), ("add", "olive oil", 3.7, "ml", "plate"),
        ("add", "salt", 0.31, "ml", "plate"), ("add", "gremolata", 14.79, "ml", "plate"),
        ("add", "basil", 0.35, "g", "plate"), ("add", "black pepper", 0.3, "ml", "plate"),
    ],
    # The egg is cracked into the pan and whisked there cold, not in the bowl (as web_frittata, same reason).
    "ui_abs_scrambled_eggs_spinach_feta": [
        ("move", "pan", "burner"), ("add", "butter", 3.7, "ml", "pan"), ("add", "spinach", 28.35, "g", "pan"),
        ("crack", "egg", "pan"), ("add", "salt", 0.3, "ml", "pan"), ("pick", "whisk"), ("stir", "pan", 35),
        ("put_down", "counter"), ("burner", "on"), ("wait_for", r"egg: cook state = set", 240), ("burner", "off"),
        ("pour", "pan", "plate", ("egg",)), ("add", "feta", 7.09, "g", "plate"),
        ("add", "crushed red pepper", 0.3, "ml", "plate"), ("add", "black pepper", 0.3, "ml", "plate"),
    ],
    # The team's Shrimp Pasta al Pomodoro (recipe_planning/catalog_supplied/), served in the pan; every food abstract.
    # Two tracks: the pot of water on one burner, the sauce pan on another. The pasta is done (9:00 in boiling water)
    # before the sauce and shrimp are (garlic 1:00, tomatoes 7:00, shrimp 3:00, plus the arm's moves), and it
    # overcooks from 13:00, so it is lifted out of the water and held (drain without a destination), as the plan says,
    # then tipped into the pan once the shrimp is cooked. Simulated stages, not food-safety measurements.
    "ui_abs_shrimp_pasta_al_pomodoro": _SHRIMP_PASTA(),
    # Negatives: the shrimp combined (and the burners off) 30 s after it went in; no drain at all; the pan's burner
    # left on. Each must fail the final check on the state, though every other step is the same.
    "ui_abs_shrimp_pasta_raw_shrimp": _SHRIMP_PASTA(shrimp_wait=False),
    "ui_abs_shrimp_pasta_no_drain": _SHRIMP_PASTA(drain=False),
    "ui_abs_shrimp_pasta_burner_left_on": _SHRIMP_PASTA(pan_off=False),
    "fruit_plate": [("move", "banana", "plate"), ("move", "kiwi", "plate"), ("move", "strawberry", "plate")],
}
# Where a job's kitchens differ (the symbolic web job keeps the sausage in the fridge; RoboCasa's is on a counter).
ENV_SCRIPTS: dict[tuple[str, str], list[tuple]] = {
    ("web_salsiccia_e_funghi", "symbolic"): [
        ("move", "pan", "burner"), ("door", "fridge", "open"), ("move", "sausage", "pan"), ("door", "fridge", "close"),
        *_FRY(["mushroom"], r"sausage: cook state = cooked", 420)[1:],
    ],
}


class Driver:
    def __init__(self, world, registry, log, run_log=None, recorder=None):
        self.world, self.reg, self.log = world, registry, log
        self.run_log, self.recorder = run_log, recorder   # the agent's run log format (run.jsonl), and its video
        self.macro = ""   # the macro step being run: the "reasoning" of each call in the run log and the video
        self.turn = 0
        self.calls: list[dict] = []
        self.burner: str | None = None
        self.burner_of: dict[str, str] = {}   # cookware -> the burner it was put on (two burners at once)
        self.held: str | None = None
        self.names = {e.name for e in world.world_map.list()}
        self.in_pan: set[str] = set()

    # -- one tool call --------------------------------------------------------------------------------------------
    def call(self, tool: str, **args):
        self.turn += 1
        text = f"{tool}({', '.join(f'{k}={json.dumps(v)}' for k, v in args.items())})"
        before = self.run_log.world() if self.run_log else []
        sim0 = self.world.clock.now()
        if self.recorder is not None:
            self.recorder.mark(self.turn)
            self.recorder.caption = (f"> {text}", f"[script] {self.macro}")
        t = time.time()
        result = self.reg.dispatch(tool, args)
        events = [m for m, _ in self.world.safety(self.world.clock.now())]  # cooking and safety up to now
        self._logged(tool, args, result, before, sim0, time.time() - t, events)
        rec = {"tool": tool, "args": args, "ok": bool(result.success), "error": result.error,
               "message": (result.message or "")[:200], "wall_s": round(time.time() - t, 1),
               "t": round(self.world.clock.now(), 1)}
        self.calls.append(rec)
        self.log(f"  {tool}({json.dumps(args)}) -> {'ok' if result.success else 'ERR ' + str(result.error)}"
                 f"  [{rec['wall_s']} s]" + ("" if result.success else f"  {rec['message'][:120]}"))
        return result

    def _logged(self, tool, args, result, before, sim0, wall, events=()) -> None:
        if self.recorder is not None:
            took = result.data.get("took", "") if isinstance(result.data, dict) else ""
            mark = "ok" if result.success else f"ERR {result.error}"
            self.recorder.caption = (self.recorder.caption[0], f"{mark}  {(result.message or '')[:110]}"
                                     + (f"   (took {took})" if took else ""))
            self.recorder.hold(1.0)
        if self.run_log is not None:
            from chefbot.agent.logging.run_log import world_diff

            self.run_log.action(self.turn, step=None, reasoning=f"[script] {self.macro}", tool=tool, args=args,
                                result={"success": bool(result.success), "error": result.error, "message": result.message},
                                data=result.data if isinstance(result.data, dict) else {},
                                world_diff=world_diff(before, self.run_log.world()), plan_diff=[],
                                events=list(events), duration_s=round(self.world.clock.now() - sim0, 2),
                                wall_s=round(wall, 3), extra_calls=[])

    def state(self) -> list[str]:
        return (self.world.observer.observe().text or "").splitlines()

    def name(self, obj: str) -> str:
        """The map's name for a job object: a category with an underscore is a label with a space on the map
        ("chicken_breast" -> "chicken breast")."""
        if obj in self.names:
            return obj
        spaced = obj.replace("_", " ")
        return spaced if spaced in self.names else obj

    # -- composite moves --------------------------------------------------------------------------------------------
    def look(self, place: str, *labels: str) -> bool:
        if not self.call("go_to", place=place).success:
            return False
        return self.call("detect", classes=[label for label in labels if label]).success

    def pick(self, obj: str) -> bool:
        obj = self.name(obj)
        # Aligned to the object first; a pan on a burner is often reachable only from in front of its burner (what
        # the LLM agent ended up doing in its uova in purgatorio run of 27 Nov).
        # Driving to "stove" rather than to the pan parks where the arm can reach the pan's handle (the 6 Nov
        # fried_sausage run).
        ways = [(obj, obj)]
        b = self.burner_of.get(obj, self.burner)
        if b and (obj == "pan" or obj in self.in_pan or obj in self.burner_of):
            ways += [("stove", obj), ("stove", b), (b, obj)]
        for _ in range(_TRIES):
            for where, stand in ways:
                if self.look(where, obj, "burner") and self.call("align", id=stand).success \
                        and self.call("pick_up", id=obj).success:
                    self.held = obj
                    return True
        raise Failure("no_grasp", obj)

    def place_on(self, dest: str) -> bool:
        if dest == "burner":
            return self._to_burner()
        dest = self.name(dest)
        # A second thing into a pan on a burner: from in front of the stove there is often a clear spot the arm
        # reaches that it does not from where go_to(pan) parks.
        ways = [(dest, dest)] + ([("stove", dest), ("stove", self.burner)] if dest == "pan" and self.burner else [])
        for _ in range(_TRIES):
            for where, stand in ways:
                if not self.look(where, dest, "burner"):
                    continue
                for _ in range(2):  # a place that times out often goes through on the next try from the same spot
                    if (self.call("align", id=stand).success and self.call("place", id=dest).success) \
                            or self.landed(dest):
                        if dest == "pan":
                            self.in_pan.add(self.held)
                        self.held = None
                        return True
        raise Failure("no_placement", f"{self.held} -> {dest}")

    def abstract(self, op: str, *args) -> None:
        """An abstract cut / add: the gripper empty (put down what it holds), stand at the target, call the tool."""
        if self.held is not None:
            self.put_down("counter")
        target = self.name(args[0] if op in ("cut", "drain") else args[3])
        into = self.name(args[1]) if op == "drain" and len(args) > 1 and args[1] else None
        for _ in range(_TRIES):
            on_stove = target in self.burner_of or (target == "pan" and self.burner)
            stands = [(target, target)] + ([("stove", target), ("stove", self.burner_of.get(target, self.burner))]
                                           if on_stove else [])
            for where, stand in stands:
                if not (self.look(where, target, *(["pan"] if into else []), "burner")
                        and self.call("align", id=stand).success):
                    continue
                r = (self.call("cut", id=target, style=args[1]) if op == "cut" else
                     self.call("drain", id=target, **({"into": into} if into else {})) if op == "drain" else
                     self.call("add_ingredient", item=args[0], amount=args[1], unit=args[2], into=target))
                if r.success:
                    return
                if r.error != "unreachable" and "out of arm reach" not in (r.message or ""):
                    raise Failure("abstract_refused", f"{op} {args}: {r.message}")
        raise Failure("abstract_unreachable", f"{op} {args}")

    def crack(self, dest: str) -> None:
        """The held egg cracked into dest: aligned in front of it, holding the egg, as place_on stands to place."""
        dest = self.name(dest)
        ways = [(dest, dest)] + ([("stove", dest), ("stove", self.burner)] if dest == "pan" and self.burner else [])
        for _ in range(_TRIES):
            for where, stand in ways:
                if self.look(where, dest, "burner") and self.call("align", id=stand).success \
                        and self.call("crack", id=dest).success:
                    if dest == "pan":
                        self.in_pan.add(self.held)
                    self.held = None
                    return
        raise Failure("no_crack", f"{self.held} -> {dest}")

    def landed(self, dest: str) -> bool:
        """The held object is no longer held and lies in or on dest anyway (it slipped in on a failed place)."""
        obj = (self.held or "").replace(" ", "_")
        lines = self.state()
        return bool(obj) and f"{obj}: held" not in lines and any(
            re.fullmatch(rf"{obj}: (inside|on) {dest.replace(' ', '_')}", line) for line in lines)

    def _to_burner(self) -> bool:
        for _ in range(_TRIES):
            if not self.look("stove", "burner"):
                continue
            seen = {e.id: e.position_world for e in self.reg.tools.detections.all() if e.label == "burner"}
            burners = sorted(seen) or [f"burner_{i}" for i in range(1, 7)]
            taken = [seen[b] for b in self.burner_of.values() if b in seen]
            free = [b for b in burners if b not in self.burner_of.values()]
            if taken:   # two burners at once: the free one farthest from the cookware already on one (a place next
                #         to it can knock it off its burner)
                free.sort(key=lambda b: -min(float(np.linalg.norm((seen[b] - t)[:2])) for t in taken) if b in seen else 0)
            for b in free:
                if self.call("align", id=b).success and self.call("place", id=b).success:
                    self.burner_of[self.held], self.burner, self.held = b, b, None
                    lines = self.state()
                    moved = [c for c, cb in self.burner_of.items() if f"{c}: on {cb}" not in lines]
                    if moved:
                        raise Failure("knocked_off", f"{', '.join(moved)} no longer on its burner after placing on {b}")
                    return True
        raise Failure("no_placement", f"{self.held} -> burner")

    def burner_power(self, on: bool, obj: str | None = None) -> None:
        b = self.burner_of.get(self.name(obj), self.burner) if obj else self.burner
        for _ in range(_TRIES):
            if self.look(b, "burner") and self.call("align", id=b).success \
                    and self.call("turn_on" if on else "turn_off", id=b).success:
                return
        raise Failure("no_power", b)

    def wait_for(self, pattern: str, max_s: float) -> None:
        waited, events = 0.0, []
        before = self.run_log.world() if self.run_log else []
        while waited < max_s:
            if any(re.search(pattern, line) for line in self.state()):
                break
            self.world.clock.sleep(10.0)
            events += [m for m, _ in self.world.safety(self.world.clock.now())]   # stage changes while waiting
            waited += 10.0
        else:
            raise Failure("not_done", f"{pattern} after {max_s} s")
        if self.run_log is not None or self.recorder is not None:  # one "wait" turn for the skipped time
            from chefbot.interface.types import ToolResult

            self.turn += 1
            if self.recorder is not None:
                self.recorder.mark(self.turn)
                self.recorder.caption = (f"> wait({waited:.0f} s)", f"[script] {self.macro}")
            self._logged("wait", {"timeout_s": waited}, ToolResult(True, None, f"waited {waited:.0f} s: {pattern}", {}),
                         before, self.world.clock.now() - waited, 0.0, events)

    def stir(self, container: str, seconds: float) -> None:
        # From the pan, then from in front of the stove (to the pan, then to its burner), as pick does.
        b = self.burner_of.get(self.name(container), self.burner)
        ways = [(container, container)] + ([("stove", container), ("stove", b)] if b else [])
        for _ in range(_TRIES):
            for where, stand in ways:
                if self.look(where, container, "burner") and self.call("align", id=stand).success \
                        and self.call("lower_into", id=container).success:
                    ok = self.call("stir", seconds=seconds).success
                    self.call("lift_out")
                    if ok:
                        return
        raise Failure("no_stir", container)

    def put_down(self, where: str) -> None:
        for _ in range(_TRIES):
            if self.look(where, where) and self.call("place", id=where).success:
                self.held = None
                return
            # the counter the robot faces: whatever counter detect named nearest
            near = [e.id for e in self.reg.tools.detections.all() if e.label == where]
            for c in near:
                if self.call("align", id=c).success and self.call("place", id=c).success:
                    self.held = None
                    return
        raise Failure("no_placement", f"{self.held} -> {where}")

    def pour(self, container: str, dest: str, food: tuple = ()) -> None:
        """Pour the container out over dest; if the container can't be picked up, move each food across by hand."""
        dest = self.name(dest)
        if self.held != container:
            try:
                self.pick(container)
            except Failure:
                if not food:
                    raise
                self.log(f"  (can't pick up the {container}: serving {', '.join(food)} one by one)")
                for f in food:
                    self.pick(self.name(f))
                    self.place_on(dest)
                return
        for _ in range(_TRIES):
            if self.look(dest, dest) and self.call("align", id=dest).success and self.call("pour", id=dest).success:
                return
        raise Failure("no_pour", f"{container} -> {dest}")

    def door(self, fixture: str, action: str) -> None:
        for _ in range(_TRIES):
            if self.look(fixture, fixture) and self.call("align", id=fixture).success \
                    and self.call(action, id=fixture).success:
                return
        raise Failure("no_door", f"{action} {fixture}")

    def run(self, script: list[tuple]) -> None:
        for step in script:
            self.log(f"{step}")
            self.macro = " ".join(str(a) for a in step)
            op, *args = step
            if op == "move":
                if self.held != self.name(args[0]):
                    self.pick(args[0])
                self.place_on(args[1])
            elif op == "burner":
                self.burner_power(args[0] == "on", *args[1:])
            elif op == "wait_for":
                self.wait_for(*args)
            elif op == "stir":
                self.stir(*args)
            elif op == "pick":
                self.pick(args[0])
            elif op == "put_down":
                self.put_down(args[0])
            elif op == "pour":
                self.pour(*args)
            elif op == "door":
                self.door(*args)
            elif op in ("cut", "add", "drain"):
                self.abstract(op, *args)
            elif op == "crack":
                if self.held != self.name(args[0]):
                    self.pick(args[0])
                self.crack(args[1])
            else:
                raise ValueError(f"unknown macro {op}")


class Failure(Exception):
    def __init__(self, mode: str, what: str):
        super().__init__(f"{mode}: {what}")
        self.mode, self.what = mode, what


def run_job(name: str, env: str, seed: int, out: Path, quiet: bool = False, video: bool = False) -> dict:
    from chefbot.agent.config import AgentConfig
    from chefbot.agent.tools.registry import ToolRegistry
    from chefbot.scripts.envs import ENVS

    log = (lambda *a: None) if quiet else (lambda m: print(m, flush=True))
    task_path = JOBS / f"{name}.yaml"
    t0 = time.time()
    world = ENVS[env](task_path, seed, "none")
    setup_s = time.time() - t0
    from chefbot import skills
    from chefbot.agent.tools.registry import SKILLS

    # The agent's robot skills plus the chefbot library's crack (offered only where the env and library allow it).
    extra = [skills.load("crack/robotapi_v1")] if env == "robocasa" else []
    if env == "robocasa" and {"cut", "add_ingredient"} <= set(library.load().tools):  # chefbot_abstract
        extra += [skills.load("cut/robotapi_v1"), skills.load("add_ingredient/robotapi_v1"), skills.load("drain/robotapi_v1")]
    registry = ToolRegistry(world.robot, world.detector, world.world_map, AgentConfig.load(),
                            robot_skills=list(SKILLS.values()) + extra)
    run_dir = out / f"{name}_{env}_s{seed}"
    if run_dir.exists():
        import shutil

        shutil.rmtree(run_dir)
    from chefbot.agent.logging.run_log import RunLog, git_commit

    run_log = RunLog(run_dir, world.clock, world.observer, full_requests=False)
    task = world.task
    plan = {"goal": task.get("goal") or name, "steps": task.get("steps") or []}
    run_log.start(task=world.name, task_file=str(task_path), seed=seed, library=library.selected(),
                  agent={"name": "scripted", "harness": "scripted_cook"}, reference_plan=plan, models={},
                  tools=[sc["function"]["name"] for sc in registry.schemas], git_commit=git_commit(REPO),
                  **{"map_dir": str(world.stack.map_dir) if world.stack is not None else None, **world.info})
    recorder = None
    if video:
        if world.stack is None:
            raise SystemExit("--video needs --env robocasa")
        from chefbot.scripts.record_rollout import Recorder

        recorder = Recorder(world.stack, registry, world.world_map, run_dir / "video.mp4", 2)
        recorder.caption = (f"{name} (scripted, no LLM): {plan['goal']}", "")
        recorder.hold(2.0)
    driver = Driver(world, registry, log, run_log, recorder)
    failure = None
    t1 = time.time()
    try:
        driver.run(ENV_SCRIPTS.get((name, env), SCRIPTS[name]))
    except Failure as f:
        failure = {"mode": f.mode, "what": f.what}
        log(f"FAILED {f}")
    except Exception as e:  # noqa: BLE001  (record what broke, keep the batch going)
        failure = {"mode": "error", "what": f"{type(e).__name__}: {e}"}
        log(f"ERROR {failure['what']}")
    run_s = time.time() - t1
    state = driver.state()
    verdict = world.success([c["tool"] for c in driver.calls if c["ok"]])
    result = {"job": name, "env": env, "seed": seed, "library": library.selected(), "success": verdict["success"],
              "missing": verdict.get("missing"), "forbidden_present": verdict.get("forbidden_present"),
              "failure": failure, "setup_wall_s": round(setup_s, 1), "run_wall_s": round(run_s, 1),
              "sim_s": round(world.clock.now(), 1), "tool_calls": len(driver.calls),
              "tool_errors": sum(not c["ok"] for c in driver.calls), "end_state": state, "calls": driver.calls}
    if recorder is not None:
        recorder.caption = (f"{'finished' if not failure else 'failed: ' + failure['mode']}",
                            f"ground truth: {'SUCCESS' if verdict['success'] else 'FAILURE'}")
        recorder.hold(3.0)
        recorder.close()
    why = f"{failure['mode']} {failure['what']}" if failure else "every macro step done"
    run_log.end(outcome="finished" if failure is None else "failed", summary=f"scripted run: {why}",
                live_plan=plan, reference_plan=plan, edits=[],
                totals={"turns": driver.turn, "tool_calls": len(driver.calls), "errors": result["tool_errors"],
                        "cost_usd": 0.0, "wall_s": round(run_s, 2), "sim_s": round(world.clock.now(), 2)},
                ground_truth=verdict, disturbances_applied=[])
    run_log.close()
    (run_dir / "result.json").write_text(json.dumps(result, indent=1))
    log(f"{name}: {'SUCCESS' if verdict['success'] else 'FAILURE'}  missing={verdict.get('missing')} "
        f"forbidden={verdict.get('forbidden_present')}  setup {setup_s:.0f} s, run {run_s:.0f} s  -> {run_dir}")
    world.close()
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", nargs="*")
    ap.add_argument("--all", action="store_true", help="every job with a script")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--env", default="robocasa", choices=["symbolic", "robocasa"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "scripted")
    ap.add_argument("--video", action="store_true", help="record the robocasa run: <run>/video.mp4 (+ video_marks.json)")
    library.add_argument(ap)
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(SCRIPTS))
        return 0
    names = list(SCRIPTS) if a.all else a.jobs
    unknown = [n for n in names if n not in SCRIPTS]
    if unknown or not names:
        raise SystemExit(f"no script for {unknown or 'nothing'}; have: {', '.join(SCRIPTS)}")
    rows = []
    for n in names:
        if a.env == "robocasa" and len(names) > 1:  # one MuJoCo kitchen per process: run each in its own
            import subprocess

            cmd = [sys.executable, "-m", "chefbot.scripts.scripted_cook", n, "--env", a.env, "--seed", str(a.seed),
                   "--out", str(a.out), "--library", library.selected()] + (["--video"] if a.video else [])
            subprocess.run(cmd, cwd=REPO)
            path = a.out / f"{n}_{a.env}_s{a.seed}" / "result.json"
            rows.append(json.loads(path.read_text()) if path.exists() else {"job": n, "success": False,
                                                                           "failure": {"mode": "crash"}})
        else:
            rows.append(run_job(n, a.env, a.seed, a.out, video=a.video))
    print(f"\n{'job':26} {'ok':4} {'failure':28} {'calls':>5} {'errs':>4} {'run_s':>6} {'sim_s':>6}")
    for r in rows:
        f = r.get("failure") or {}
        print(f"{r['job']:26} {'yes' if r['success'] else 'no':4} {(f.get('mode', '') + ' ' + f.get('what', ''))[:28]:28} "
              f"{r.get('tool_calls', 0):5} {r.get('tool_errors', 0):4} {r.get('run_wall_s', 0):6} {r.get('sim_s', 0):6}")
    return 0 if all(r["success"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
