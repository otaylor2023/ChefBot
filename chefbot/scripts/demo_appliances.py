"""Scripted demo of the appliance tools in RoboCasa (no LLM): toaster, oven and microwave power, a lid on a saucepan,
and check_doneness, called through the agent's tool registry as the agent would call them.

    python -m chefbot.scripts.demo_appliances                      # layout 2 (toaster, oven, microwave, stove)
    python -m chefbot.scripts.demo_appliances --video --out rollouts
    python -m chefbot.scripts.demo_appliances --job chefbot/jobs/covered_egg.yaml   # the job, scripted, arm and all

Setup steps the robot cannot do yet are scripted and say so ("setup:"): the bread is set down in a toaster slot
(no slot placement), the saucepan on a burner with an egg in it (to keep the demo short). Everything else is a
tool call. Time while cooking is skipped as the agent's wait does (RoboCasaClock: no physics while idle).
Prints each call and the kitchen's ground-truth lines that changed; exits 1 if a check fails.
"""

from __future__ import annotations

import os
import sys

if "--library" not in sys.argv:
    os.environ.setdefault("CHEFBOT_LIBRARY", "chefbot")  # cover, uncover, check_doneness are the chefbot library's

import argparse  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402

from chefbot import skills  # noqa: E402
from chefbot.agent.config import AgentConfig  # noqa: E402
from chefbot.agent.tools.registry import SKILLS, ToolRegistry  # noqa: E402
from chefbot.agent.world.map import WorldMap  # noqa: E402
from chefbot.environments.robocasa import lids  # noqa: E402
from chefbot.environments.robocasa.appliances import burner_position, burners, put_in_toaster_slot  # noqa: E402
from chefbot.environments.robocasa.build_map import SEMANTIC_MAP_FILE, build_map  # noqa: E402
from chefbot.environments.robocasa.config import RoboCasaConfig  # noqa: E402
from chefbot.environments.robocasa.detector import scene_objects  # noqa: E402
from chefbot.environments.robocasa.env import RoboCasaEnv  # noqa: E402
from chefbot.environments.robocasa.kitchen_state import RoboCasaClock, RoboCasaKitchen  # noqa: E402
from chefbot.environments.robocasa.serve import wire_stack  # noqa: E402
from chefbot.environments.symbolic.world import Timing  # noqa: E402
from chefbot.interface.types import ToolResult  # noqa: E402
from chefbot.robot.config import RobotConfig  # noqa: E402

OBJECTS = (
    {"category": "saucepan", "model": "lightwheel/saucepan/Saucepan002", "surface": "counter"},
    {"category": "saucepan_lid", "model": "lightwheel/saucepan/Saucepan002/Saucepan002_Lid", "surface": "counter"},
    {"category": "bread", "model": "aigen_objs/bread/bread_0", "surface": "counter"},
    {"category": "egg", "model": "aigen_objs/egg/egg_0", "surface": "counter"},
)


class Demo:
    def __init__(self, layout: int, style: int, video: Path | None, objects: tuple = OBJECTS):
        config = RoboCasaConfig.load(layout=layout, style=style, objects=tuple(objects))
        self.env = RoboCasaEnv(config, render=video is not None)
        map_dir = Path(tempfile.mkdtemp(prefix="chefbot_appliances_map_"))
        build_map(self.env, map_dir)
        self.stack = wire_stack(self.env, map_dir, RobotConfig.load())
        self.kitchen = RoboCasaKitchen(self.env, self.stack.robot._fixture_actuator, Timing.load())
        self.stack.detector.doneness_of = self.kitchen.doneness  # as scripts/envs.py wires it for run_agent
        self.clock = RoboCasaClock(self.kitchen)
        self.map = WorldMap.load(map_dir / SEMANTIC_MAP_FILE)
        robot_skills = list(SKILLS.values()) + [skills.load("cover/robotapi_v1"), skills.load("uncover/robotapi_v1")]
        self.registry = ToolRegistry(self.stack.robot, self.stack.detector, self.map, AgentConfig.load(),
                                     robot_skills=robot_skills)  # fmt: skip
        self.recorder = None
        if video is not None:
            from chefbot.scripts.record_rollout import Recorder

            self.recorder = Recorder(self.stack, self.registry, self.map, video)
        self.log: list[dict] = []
        self.failed: list[str] = []
        self.called: list[str] = []  # tools that succeeded, for a job's expect_tools
        self._lines = set(self.kitchen.describe().splitlines())

    # -- steps ------------------------------------------------------------------------------------------------------

    def call(self, name: str, **args) -> ToolResult:
        call = f"> {name}({', '.join(f'{k}={json.dumps(v)}' for k, v in args.items())})"
        self._caption(call, "...")
        result = self.registry.dispatch(name, args)
        if result.success:
            self.called.append(name)
        summary = f"{'ok' if result.success else 'FAILED: ' + str(result.error)}  {result.message}".strip()
        print(f"{call}\n  {summary}", flush=True)
        self._caption(call, summary[:150])
        self.log.append({"tool": name, "args": args, "success": result.success, "error": result.error,
                         "message": result.message})  # fmt: skip
        self._hold(1.0)
        return result

    def setup(self, what: str, fn) -> None:
        print(f"setup: {what} (scripted)", flush=True)
        with self.env.lock:
            fn()
            mujoco.mj_forward(self.env.model, self.env.data)
        for _ in range(10):
            self.env.wait_for_next_tick(0.05)
        self._caption(f"setup: {what} (scripted)", "")
        self._hold(1.0)
        self.log.append({"setup": what})

    def wait(self, seconds: float) -> None:
        print(f"  ... {seconds:.0f} s pass", flush=True)
        self._caption(f"wait {seconds:.0f} s (time skipped while idle)", "")
        for _ in range(int(seconds)):
            self.clock.sleep(1.0)
        self._hold(0.8)

    def changes(self) -> list[str]:
        lines = set(self.kitchen.describe().splitlines())
        new = sorted(line for line in lines - self._lines if not line.startswith(("held:",)))
        self._lines = lines
        for line in new:
            print(f"  | {line}", flush=True)
        return new

    def check(self, what: str, ok: bool) -> None:
        print(f"  CHECK {what}: {'pass' if ok else 'FAIL'}", flush=True)
        self.log.append({"check": what, "pass": bool(ok)})
        if not ok:
            self.failed.append(what)

    def truth(self, line: str) -> bool:
        return any(have.startswith(line) for have in self.kitchen.describe().splitlines())

    def find(self, label: str) -> str | None:
        result = self.call("detect", classes=[label])
        found = [d["id"] for d in result.data.get("detections", []) if d["label"] == label]
        return found[0] if found else None

    def close(self) -> None:
        self.stack.robot.stop()
        if self.recorder is not None:
            self.recorder.close()
        self.env.close()

    def _caption(self, a: str, b: str) -> None:
        if self.recorder is not None:
            self.recorder.caption = (a, b)

    def _hold(self, seconds: float) -> None:
        if self.recorder is not None:
            self.recorder.hold(seconds)

    # -- scene helpers ----------------------------------------------------------------------------------------------

    def body(self, label: str) -> int:
        return next(body for _, l, body in scene_objects(self.env) if l == label)


def run(demo: Demo, parts: set[str]) -> None:
    demo._caption("appliances demo: toaster, oven, microwave, a lid, check_doneness", "")
    demo._hold(1.0)
    demo.changes()

    if "toaster" in parts:
        toaster_part(demo)
    if "power" in parts:
        power_part(demo)
    if "lid" in parts:
        lid_part(demo)


def toaster_part(demo: Demo) -> None:
    env = demo.env
    demo.setup("bread into a toaster slot", lambda: put_in_toaster_slot(env, demo.body("bread")))
    demo.call("go_to", place="toaster")
    toaster = demo.find("toaster")
    demo.call("align", id=toaster)
    demo.call("check_doneness", id=toaster)
    on = demo.call("turn_on", id=toaster)
    demo.check("turn_on toaster succeeds", on.success)
    demo.changes()
    demo.check("toaster: on", demo.truth("toaster: on"))
    demo.wait(90)
    done = demo.call("check_doneness", id=toaster)
    demo.check("bread warm after 90 s", "bread: warm" in done.message)
    demo.wait(70)
    demo.changes()
    demo.check("toaster popped (off) after its cycle", demo.truth("toaster: off"))
    demo.check("bread toasted", demo.truth("bread: cook state = toasted"))
    demo.call("check_doneness", id=toaster)
    events = demo.kitchen.safety(demo.kitchen.now())
    print(f"  events: {[e for e, _ in events]}")



def power_part(demo: Demo) -> None:
    demo.call("go_to", place="oven")
    oven = demo.find("oven")
    if oven:
        demo.call("align", id=oven)
        demo.check("turn_on oven succeeds", demo.call("turn_on", id=oven).success)
        demo.changes()
        demo.check("oven: on", demo.truth("oven: on"))
        demo.call("turn_off", id=oven)
        demo.check("oven: off", demo.truth("oven: off"))
    demo.call("go_to", place="microwave")
    microwave = demo.find("microwave")
    if microwave:
        demo.call("align", id=microwave)
        demo.check("turn_on microwave succeeds", demo.call("turn_on", id=microwave).success)
        demo.check("microwave: on", demo.truth("microwave: on"))
        demo.call("turn_off", id=microwave)
        demo.check("microwave: off", demo.truth("microwave: off"))



def lid_part(demo: Demo) -> None:
    env = demo.env
    pan, egg = demo.body("saucepan"), demo.body("egg")
    with env.lock:
        burner = burners(env)[0]
        spot = burner_position(env, burner)

    def pan_on_burner() -> None:
        lids.place_upright(env, pan, spot[:2], spot[2])
        mujoco.mj_kinematics(env.model, env.data)
        middle, _, _ = lids.opening(env, pan)
        from chefbot.environments.robocasa.objects import object_points

        floor = float(object_points(env, pan)[:, 2].min()) + 0.012
        lids.place_upright(env, egg, middle, floor)

    demo.setup(f"saucepan on {burner.name} with the egg in it", pan_on_burner)
    demo.changes()
    demo.check("egg inside saucepan", demo.truth("egg: inside saucepan"))
    # The lid: picked up with the arm and carried to the pot (cover uses the lid in the gripper).
    demo.call("go_to", place="saucepan lid")
    lid = demo.find("saucepan lid")
    held = lid is not None and demo.call("align", id=lid).success and demo.call("pick_up", id=lid).success
    demo.check("pick_up the lid (arm)", held)
    if not held:
        demo.setup("lid next to the saucepan", lambda: lids.set_aside(env, demo.body("saucepan lid"), pan, spot[:2]))
    demo.call("go_to", place=burner.name)
    pot = demo.find("saucepan")
    if pot is None:
        demo.check("saucepan visible", False)
        return
    demo.call("align", id=pot)
    pot = demo.find("saucepan") or pot
    demo.check(f"turn_on {burner.name} succeeds", demo.call("turn_on", id=burner.name).success)
    cover = demo.call("cover", id=pot)
    demo.check("cover succeeds", cover.success)
    demo.changes()
    demo.check("saucepan covered by the lid", demo.truth("saucepan: covered by saucepan_lid"))
    before = demo.kitchen.heat.get("egg", 0.0)
    demo.wait(60)
    looked = demo.call("check_doneness", id=pot)
    demo.check("check_doneness reports the egg", "egg:" in looked.message)
    heat = demo.kitchen.heat.get("egg", 0.0) - before
    demo.check(f"covered egg heated faster ({heat:.0f} s of heat in a 60 s wait)", heat >= 60 * demo.kitchen.timing.covered_rate - 1)
    uncover = demo.call("uncover", id=pot)
    demo.check("uncover succeeds", uncover.success)
    demo.changes()
    demo.check("saucepan uncovered", demo.truth("saucepan: uncovered"))
    demo.wait(90)
    demo.call("check_doneness", id=pot)
    demo.call("turn_off", id=burner.name)
    demo.changes()


def covered_egg_job(demo: Demo) -> None:
    """chefbot/jobs/covered_egg.yaml by tool calls only (the arm moves the saucepan, the egg and the lid)."""
    env = demo.env
    burner = next(b.name for b in burners(env) if b.location.startswith("front"))

    def step(name: str, **args) -> bool:
        ok = demo.call(name, **args).success
        if not ok:
            demo.check(f"{name}({args})", False)
        return ok

    def fetch(label: str, to: str, to_label: str) -> bool:
        if not step("go_to", place=label):
            return False
        item = demo.find(label)
        if item is None or not step("align", id=item) or not step("pick_up", id=item) or not step("go_to", place=to):
            return False
        target = demo.find(to_label) if to_label != "burner" else (demo.find("burner") and to)
        if target is None:
            return False
        demo.call("align", id=target)  # may be unreachable on the stovetop: place from where go_to stood
        return step("place", id=target)

    # The egg goes in on the counter (the arm cannot reach into a pan on the stovetop), then the pan, egg and all.
    if not (fetch("egg", "saucepan", "saucepan") and fetch("saucepan", burner, "burner")):
        return
    demo.changes()
    if not step("go_to", place="saucepan lid"):
        return
    lid = demo.find("saucepan lid")
    if lid is None or not step("align", id=lid) or not step("pick_up", id=lid) or not step("go_to", place="saucepan"):
        return
    pot = demo.find("saucepan")
    demo.call("detect", classes=["saucepan", "burner"])
    if pot is None or not step("cover", id=pot) or not step("turn_on", id=burner):
        return
    demo.changes()
    for _ in range(40):
        if "egg: set" in demo.call("check_doneness", id=pot).message:
            break
        demo.wait(10)
    step("uncover", id=pot)
    step("turn_off", id=burner)
    demo.changes()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", type=int, default=2)
    parser.add_argument("--style", type=int, default=2)
    parser.add_argument("--video", action="store_true", help="record a video (and a JSON log) to --out")
    parser.add_argument("--out", type=Path, default=Path("rollouts"))
    parser.add_argument("--library", help="(read before parsing; default chefbot here)")
    parser.add_argument("--parts", default="toaster,power,lid", help="which parts to run (toaster, power, lid)")
    parser.add_argument("--job", type=Path, help="run this job (covered_egg) by script instead, and judge its success rules")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    job = None
    if args.job is not None:
        import yaml

        from chefbot.environments.success import check_success

        job = yaml.safe_load(args.job.read_text())
        spec = job["robocasa"]
        args.layout, args.style = int(spec["layout"]), int(spec.get("style", spec["layout"]))
    stem = f"{job['name'] if job else 'appliances'}_layout{args.layout:03d}_style{args.style:03d}"
    objects = tuple(dict(o) for o in job["robocasa"]["objects"]) if job else OBJECTS
    demo = Demo(args.layout, args.style, args.out / f"{stem}.mp4" if args.video else None, objects)
    try:
        if job is None:
            run(demo, set(args.parts.split(",")))
        else:
            covered_egg_job(demo)
            verdict = check_success(job["robocasa"]["success"], demo.kitchen.describe().splitlines(), demo.called)
            print(f"\njob {job['name']}: {'SUCCESS' if verdict['success'] else 'FAILED'} {verdict}")
            demo.check(f"job {job['name']} success rules", verdict["success"])
            demo.log.append({"job": job["name"], "verdict": verdict})
    finally:
        demo.close()
        (args.out / f"{stem}.json").write_text(json.dumps(demo.log, indent=2))
    print(f"\n{len(demo.failed)} checks failed" + (f": {', '.join(demo.failed)}" if demo.failed else ""))
    print(f"log: {args.out / f'{stem}.json'}" + (f"   video: {args.out / f'{stem}.mp4'}" if args.video else ""))
    return 1 if demo.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
