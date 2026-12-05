"""Cook a job with a hand-written script of robot tool calls: no LLM, no planner, no judge. A free check that a
recipe can be done at all in a kitchen (its objects spawn, get picked, placed, heated, stirred, served), and that
the job's success rules pass on the end state.

    python -m chefbot.scripts.scripted_cook hot_dog --env robocasa --library chefbot
    python -m chefbot.scripts.scripted_cook --all --env robocasa --library chefbot --out runs/scripted
    python -m chefbot.scripts.scripted_cook --list

Each script is a list of macro steps (SCRIPTS below), expanded into the agent's own tools (go_to, detect, align,
pick_up, place, turn_on, lower_into, stir, lift_out, pour) through the same ToolRegistry the agent uses, with a
few retries where the agent would retry (an align or place that times out). Waiting skips sim time as the agent's
wait does (the clock's sleep, robot idle). Writes <out>/<job>_<env>_s<seed>/result.json: every call, its result,
the end state, the success verdict, wall time.

Macros:
  ("move", obj, dest)          pick obj up, carry it to dest (an object, a fixture name, or "burner": any burner
                               the arm can reach) and place it there
  ("burner", "on" | "off")     the burner the pan was put on
  ("wait_for", regex, max_s)   skip time in 10 s steps until a state line matches (cooking done), at most max_s
  ("stir", container, s)       with the held utensil: lower it into the container, stir s seconds, lift it out
  ("pick", obj) / ("put_down", where)
  ("door", fixture, "open" | "close")
  ("pour", container, dest)    pick up the container (unless held), carry it to dest and pour it out there
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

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
    def __init__(self, world, registry, log):
        self.world, self.reg, self.log = world, registry, log
        self.calls: list[dict] = []
        self.burner: str | None = None
        self.held: str | None = None
        self.names = {e.name for e in world.world_map.list()}
        self.in_pan: set[str] = set()

    # -- one tool call --------------------------------------------------------------------------------------------
    def call(self, tool: str, **args):
        t = time.time()
        result = self.reg.dispatch(tool, args)
        self.world.safety(self.world.clock.now())  # cooking and safety up to now, as the agent loop's bus does
        rec = {"tool": tool, "args": args, "ok": bool(result.success), "error": result.error,
               "message": (result.message or "")[:200], "wall_s": round(time.time() - t, 1),
               "t": round(self.world.clock.now(), 1)}
        self.calls.append(rec)
        self.log(f"  {tool}({json.dumps(args)}) -> {'ok' if result.success else 'ERR ' + str(result.error)}"
                 f"  [{rec['wall_s']} s]" + ("" if result.success else f"  {rec['message'][:120]}"))
        return result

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
        if self.burner and (obj == "pan" or obj in self.in_pan):
            ways += [("stove", obj), ("stove", self.burner), (self.burner, obj)]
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
            burners = sorted({e.id for e in self.reg.tools.detections.all() if e.label == "burner"}) or \
                [f"burner_{i}" for i in range(1, 7)]
            for b in burners:
                if self.call("align", id=b).success and self.call("place", id=b).success:
                    self.burner, self.held = b, None
                    return True
        raise Failure("no_placement", f"{self.held} -> burner")

    def burner_power(self, on: bool) -> None:
        for _ in range(_TRIES):
            if self.look(self.burner, "burner") and self.call("align", id=self.burner).success \
                    and self.call("turn_on" if on else "turn_off", id=self.burner).success:
                return
        raise Failure("no_power", self.burner)

    def wait_for(self, pattern: str, max_s: float) -> None:
        waited = 0.0
        while waited < max_s:
            if any(re.search(pattern, line) for line in self.state()):
                return
            self.world.clock.sleep(10.0)
            self.world.safety(self.world.clock.now())
            waited += 10.0
        raise Failure("not_done", f"{pattern} after {max_s} s")

    def stir(self, container: str, seconds: float) -> None:
        for _ in range(_TRIES):
            if self.look(container, container) and self.call("align", id=container).success \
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
            op, *args = step
            if op == "move":
                if self.held != self.name(args[0]):
                    self.pick(args[0])
                self.place_on(args[1])
            elif op == "burner":
                self.burner_power(args[0] == "on")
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
            else:
                raise ValueError(f"unknown macro {op}")


class Failure(Exception):
    def __init__(self, mode: str, what: str):
        super().__init__(f"{mode}: {what}")
        self.mode, self.what = mode, what


def run_job(name: str, env: str, seed: int, out: Path, quiet: bool = False) -> dict:
    from chefbot.agent.config import AgentConfig
    from chefbot.agent.tools.registry import ToolRegistry
    from chefbot.scripts.envs import ENVS

    log = (lambda *a: None) if quiet else (lambda m: print(m, flush=True))
    task_path = JOBS / f"{name}.yaml"
    t0 = time.time()
    world = ENVS[env](task_path, seed, "none")
    setup_s = time.time() - t0
    registry = ToolRegistry(world.robot, world.detector, world.world_map, AgentConfig.load())
    driver = Driver(world, registry, log)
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
    run_dir = out / f"{name}_{env}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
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
                   "--out", str(a.out), "--library", library.selected()]
            subprocess.run(cmd, cwd=REPO)
            path = a.out / f"{n}_{a.env}_s{a.seed}" / "result.json"
            rows.append(json.loads(path.read_text()) if path.exists() else {"job": n, "success": False,
                                                                           "failure": {"mode": "crash"}})
        else:
            rows.append(run_job(n, a.env, a.seed, a.out))
    print(f"\n{'job':26} {'ok':4} {'failure':28} {'calls':>5} {'errs':>4} {'run_s':>6} {'sim_s':>6}")
    for r in rows:
        f = r.get("failure") or {}
        print(f"{r['job']:26} {'yes' if r['success'] else 'no':4} {(f.get('mode', '') + ' ' + f.get('what', ''))[:28]:28} "
              f"{r.get('tool_calls', 0):5} {r.get('tool_errors', 0):4} {r.get('run_wall_s', 0):6} {r.get('sim_s', 0):6}")
    return 0 if all(r["success"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
