"""Run a bound recipe job in ChefBot's symbolic simulator, through ChefBot's own agent loop, with a scripted policy
(no LLM): the binding's abstract ops are expanded into the sim's tool calls (go_to, detect, align, pick_up, place,
open, close, lower_into, squeeze, release, lift_out, stir, pour, turn_on, turn_off, wait, set_status, complete,
finish). Each step's `complete` is judged by ground truth (TruthChecker on the world's relation lines), and the run
is judged at the end by the job's `symbolic.success` rules (Scenario.success), not by "no exception".

A binding report that is not executable is REFUSED before any scene is built (that is the negative-case gate).

    PYTHONPATH=<ChefBot checkout> <ChefBot venv>/bin/python sim_integration/run_sim.py <recipe dir> <tag>
    PYTHONPATH=... python sim_integration/run_sim.py --all          # every job + every negative case
"""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


class Refused(Exception):
    pass


def gate(binding: dict) -> None:
    if not binding.get("executable") or not binding.get("job") or not binding.get("script"):
        raise Refused("; ".join(f"[{b['kind']}] {b['subject']}: {b['why']}" for b in binding.get("blockers", [])) or "not executable")


def policy_for(script: list, job: dict, ref: dict, log: list):
    """A generator of (tool, args). `ref['session']` is the live AgentSession (its clock and perception)."""
    from chefbot.tests.environments.symbolic.scripted import nearest, visible
    objs = {o["name"]: o for o in job["symbolic"]["objects"]}
    home = {n: (o.get("on") or o.get("in")) for n, o in objs.items()}
    in_fridge = {n for n, o in objs.items() if o.get("in") == "fridge"}
    fridge_uses = [op[1] for op in script if op[0] in ("crack", "put") and op[1] in in_fridge]
    st = {"held": None, "fridge_open": False, "lit": {}, "t_food": {}, "pending_on": None, "active": None, "stirred": {},
          "lowered": None}

    def S():
        return ref["session"]

    def now():
        return S().clock.now()

    def label(name):
        o = objs.get(name)
        return (o.get("kind") if o and o.get("kind") else name.rsplit("_", 1)[0] if name.rsplit("_", 1)[-1].isdigit() else name).replace("_", " ")

    def at(place, cls=None):
        yield "go_to", {"place": place}
        yield "detect", {"classes": [cls or label(place)]}
        yield "align", {"id": place}
        st["lowered"] = None

    def fetch(obj):
        if st["held"] == obj:
            return
        if st["held"]:
            yield from put_back()
        if obj in in_fridge:
            yield "go_to", {"place": "fridge"}
            yield "detect", {"classes": ["fridge handle"]}
            yield (lambda s: ("align", {"id": visible(s, "fridge handle")[0]}))
            if not st["fridge_open"]:
                yield (lambda s: ("open", {"id": visible(s, "fridge handle")[0]}))
                st["fridge_open"] = True
            yield "detect", {"classes": [label(obj), "fridge handle"]}
            yield "align", {"id": obj}
            yield "pick_up", {"id": obj}
            in_fridge.discard(obj)
            fridge_uses.remove(obj)
            if not fridge_uses:
                yield "close", {"id": "fridge"}
                st["fridge_open"] = False
        else:
            yield from at(obj)
            yield "pick_up", {"id": obj}
        st["held"] = obj

    def put_back():
        obj, st["held"] = st["held"], None
        where = home.get(obj) if home.get(obj) not in (None, "fridge") else "counter_1"
        yield from at(where, "counter" if where.startswith("counter") else None)
        yield "place", {"id": where}

    def into(dest, tool, args):
        """Align at dest; light its burner first when the heat step is pending (the sim's 30 s empty-burner rule)."""
        yield from at(dest)
        if st["pending_on"] and st["pending_on"][0] == dest:
            pan, sid = st["pending_on"]
            yield "detect", {"classes": ["burner", label(pan)]}
            yield nearest("burner", label(pan), "turn_on")
            st["lit"][pan] = True
            yield "complete", {"step_id": sid}
            st["pending_on"] = None
            if st.get("activate_after_light"):
                yield "set_status", {"step_id": st.pop("activate_after_light"), "status": "active"}
        yield tool, args
        if st["lit"].get(dest) and dest not in st["t_food"]:
            st["t_food"][dest] = now()

    def stir(tool, pan, seconds):
        yield from fetch(tool)
        if st["lowered"] != pan:
            yield from at(pan)
            yield "lower_into", {"id": pan}
            st["lowered"] = pan
        left = seconds
        while left > 0:
            chunk = min(60.0, left)
            yield "stir", {"seconds": round(chunk, 1)}
            if st["lit"].get(pan):
                st["stirred"][pan] = st["stirred"].get(pan, 0.0) + chunk
            left -= chunk

    def gen():
        steps = []
        for op in script:
            kind = op[0]
            if kind == "step":
                if st["active"] and st["active"] not in deferred:
                    yield "complete", {"step_id": st["active"]}
                st["active"] = op[1]
                steps.append(op[1])
                if set(deps.get(op[1], [])) & {sid for sid in deferred if st["pending_on"] and st["pending_on"][1] == sid}:
                    st["activate_after_light"] = op[1]   # its heat step completes when the burner is lit
                else:
                    yield "set_status", {"step_id": op[1], "status": "active"}
            elif kind == "crack":
                _, egg, cracker, dest = op
                yield from fetch(egg)
                yield from at(cracker)
                yield "place", {"id": cracker}
                st["held"] = None
                yield "pick_up", {"id": cracker}
                st["held"] = cracker
                yield from at(dest)
                yield "lower_into", {"id": dest}
                yield "squeeze", {}
                yield "release", {}
                yield "lift_out", {}
                yield from at("trash_can", "trash can")
                yield "pour", {"id": "trash_can"}
                yield from put_back()
            elif kind == "put":
                _, obj, dest = op
                yield from fetch(obj)
                yield from into(dest, "place", {"id": dest})
                st["held"] = None
            elif kind == "pour":
                _, src, dest = op
                yield from fetch(src)
                yield from into(dest, "pour", {"id": dest})
                if st.get("near_stove") and st["lit"].get(dest):
                    home[src] = "stove"                # set it down beside the pan: the food is already heating
                    yield "place", {"id": "stove"}
                    st["held"] = None
                else:
                    yield from put_back()
            elif kind == "whisk":
                _, tool, dest, secs = op
                yield from fetch(tool)
                yield from at(dest)
                yield "lower_into", {"id": dest}
                yield "squeeze", {}
                yield "wait", {"timeout_s": secs}
                yield "release", {}
                yield "lift_out", {}
                yield from put_back()
            elif kind == "stir_in":
                _, tool, dest, secs = op
                yield from stir(tool, dest, secs)
            elif kind == "on_burner":
                pan, stage = op[1], (op[2] if len(op) > 2 else None)
                if stage:                              # one gripper: the stirring tool waits on the stove
                    yield from fetch(stage)
                    yield from at("stove")
                    yield "place", {"id": "stove"}
                    st["held"] = None
                    home[stage] = "stove"
                    st["near_stove"] = True
                yield from fetch(pan)
                yield "go_to", {"place": "stove"}
                yield "detect", {"classes": ["burner"]}
                yield (lambda s: ("align", {"id": visible(s, "burner")[0]}))
                yield (lambda s: ("place", {"id": visible(s, "burner")[0]}))
                st["held"] = None
                st["pending_on"] = (pan, st["active"])
                deferred.add(st["active"])
                yield "set_status", {"step_id": st["active"], "status": "waiting",
                                     "note": "pan on the burner; lit right before the food goes in"}
                st["active"] = None
            elif kind == "on_burner_lit":            # food already in it: on the burner and lit at once
                pan = op[1]
                yield from fetch(pan)
                yield "go_to", {"place": "stove"}
                yield "detect", {"classes": ["burner"]}
                yield (lambda s: ("align", {"id": visible(s, "burner")[0]}))
                yield (lambda s: ("place", {"id": visible(s, "burner")[0]}))
                st["held"] = None
                yield "detect", {"classes": ["burner", label(pan)]}
                yield nearest("burner", label(pan), "turn_on")
                st["lit"][pan] = True
                st["t_food"].setdefault(pan, now())
            elif kind in ("burner_on", "complete"):
                pass                                  # handled by into() (the burner is lit right before food goes in)
            elif kind in ("stir_until_heat", "wait_until_heat"):
                _, tool, pan, aim = op[:4]
                min_stir, ceiling = (op[4], op[5]) if len(op) > 5 else (0, None)
                if kind == "stir_until_heat":
                    yield from fetch(tool)
                    if st["lowered"] != pan:
                        yield from at(pan)
                        yield "lower_into", {"id": pan}
                        st["lowered"] = pan
                    while True:                        # the robot's own clock and its own stirring count, no ground truth
                        heat = now() - st["t_food"][pan]
                        left = max(aim - heat, min_stir - st["stirred"].get(pan, 0.0))
                        if left <= 1:
                            break
                        if ceiling is not None and heat + left >= ceiling - 20:
                            left = max(0.0, ceiling - 20 - heat)
                            if left <= 1:
                                break
                        yield "stir", {"seconds": round(min(60.0, left), 1)}
                        st["stirred"][pan] = st["stirred"].get(pan, 0.0) + min(60.0, left)
                    yield "lift_out", {}
                    st["lowered"] = None
                else:
                    left = aim - (now() - st["t_food"][pan])
                    if left > 0:
                        yield "wait", {"timeout_s": round(left, 1)}
                log.append({"cook_heat_s_at_end_of_step": round(now() - st["t_food"][pan], 1), "aim_s": aim})
            elif kind == "burner_off":
                pan = op[1]                            # burners can be switched with a tool in the hand
                yield from at(pan)
                yield "detect", {"classes": ["burner", label(pan)]}
                yield nearest("burner", label(pan), "align")
                yield nearest("burner", label(pan), "turn_off")
            elif kind == "wait":
                yield "wait", {"timeout_s": op[1]}
            else:
                raise ValueError(f"unknown op {op}")
        if st["held"]:
            yield from put_back()
        if st["active"]:
            yield "complete", {"step_id": st["active"]}
        yield "finish", {"summary": "script ended"}

    deferred: set = set()
    deps = {x["id"]: x.get("depends_on", []) for x in job["steps"]}
    return gen()


class GenPolicy:
    def __init__(self, ref, it):
        self._ref, self._it = ref, it

    def chat(self, messages, tools=None, **kwargs):
        from chefbot.tests.environments.symbolic.scripted import reply
        try:
            step = next(self._it)
        except StopIteration:
            return reply("finish", summary="script ended", abandon=True)
        tool, args = step(self._ref["session"]) if callable(step) else step
        return reply(tool, **args)


def run(recipe_dir: Path, tag: str, out_root: Path) -> dict:
    from chefbot.agent.config import AgentConfig, LoopConfig
    from chefbot.agent.harnesses.plan_loop.runner import AgentRunner, AgentSession
    from chefbot.agent.logging.run_log import read_timeline
    from chefbot.agent.plan.model import Plan
    from chefbot.agent.world.map import WorldMap
    from chefbot.environments.symbolic.scenario import Scenario
    from chefbot.tests.environments.symbolic.scripted import TruthChecker
    binding = json.loads((recipe_dir / f"binding_{tag}.json").read_text())
    try:
        gate(binding)
    except Refused as e:
        return {"recipe": recipe_dir.name, "tag": tag, "ran": False, "refused": str(e)}
    job_path = recipe_dir / f"job_{tag}.yaml"
    truth = {k: [r for r in v if not r.startswith("__")] for k, v in
             json.loads((recipe_dir / f"truth_{tag}.json").read_text()).items()}
    sc = Scenario.load(job_path, seed=0, noise="off")
    out = out_root / f"{recipe_dir.name}_{tag}"
    if out.exists():
        import shutil
        shutil.rmtree(out)                       # a run's timeline is appended to: start clean
    ref, log = {}, []
    session = AgentSession.build(
        Plan.from_dict(sc.task), sc.robot, sc.detector, WorldMap.from_dict(sc.map), sc.clock, out,
        TruthChecker(truth), sc.observer, LoopConfig(max_turns=int(sc.task.get("limits", {}).get("max_turns", 400))),
        AgentConfig.load(), operator=lambda r: "abort", system_prompt="scripted (sim_integration/run_sim.py)")
    session.bus.add_safety(sc.safety)
    session.log.start(task=sc.name, reference_plan=sc.task)
    ref["session"] = session
    runner = AgentRunner(session, GenPolicy(ref, policy_for(json.loads((recipe_dir / f"script_{tag}.json").read_text()),
                                                            sc.task, ref, log)),
                         before_turn=lambda s: sc.on_plan({x.id: x.status for x in s.store.live.steps}),
                         after_action=lambda s, tool, args, result, text: sc.on_tool(tool))
    outcome = runner.run()
    tl = read_timeline(session.log.dir)
    actions = [r for r in tl if r["kind"] == "action"]
    failed = [(r["turn"], r["tool"], r["result"]["message"]) for r in actions if not r["result"]["success"]]
    tools_called = [r["tool"] for r in actions if r["result"]["success"]]
    result = sc.success(tools_called)
    steps = {x.id: x.status for x in session.store.live.steps}
    final = sc.world.describe()
    (out / "final_state.txt").write_text(final + "\n")
    rep = {"recipe": recipe_dir.name, "tag": tag, "ran": True, "outcome": list(outcome), "sim_time_s": round(sc.world.t, 1),
           "tool_calls": len(actions), "failed_calls": failed, "step_status": steps, "success": result,
           "reached_expected_final_state": bool(result["success"]) and not failed and all(v == "done" for v in steps.values()),
           "cook_log": log, "run_dir": str(out.relative_to(HERE.parent))}
    (out / "sim_result.json").write_text(json.dumps(rep, indent=1))
    return rep


def main(argv):
    import chefbot
    repo = Path(chefbot.__file__).resolve().parents[1]
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    out_root = HERE.parent / "runs" / "sim_integration"
    out_root.mkdir(parents=True, exist_ok=True)
    if argv and argv[0] == "--all":
        targets = [(d, p.stem.split("_", 1)[1]) for d in sorted((HERE / "recipes").iterdir())
                   for p in sorted(d.glob("binding_*.json"))]
        targets += [(d, "case") for d in sorted((HERE / "negative").iterdir())]
    else:
        targets = [(Path(argv[0]), argv[1])]
    results = []
    for d, tag in targets:
        r = run(d, tag, out_root)
        r["chefbot_commit"] = commit
        results.append(r)
        if r["ran"]:
            print(f"{d.name:<38} {tag:<10} RAN  expected_final_state={r['reached_expected_final_state']} "
                  f"missing={r['success']['missing']} forbidden={r['success']['forbidden_present']} "
                  f"failed_calls={len(r['failed_calls'])} steps={r['step_status']} t={r['sim_time_s']}s")
        else:
            print(f"{d.name:<38} {tag:<10} REFUSED before execution: {r['refused'][:110]}")
    (HERE / "sim_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
