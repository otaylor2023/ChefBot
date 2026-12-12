"""The real agent's workspace: its brief (AGENTS.md, which Codex reads), ./robot, the robot API's and the cooking kit's
docs (generated from the code), and programs/ for its own programs."""

from __future__ import annotations

import ast
import inspect
import shutil
import stat
from pathlib import Path

from chefbot.realagent.jobs import KIT, REPO

HERE = Path(__file__).resolve().parent

EXAMPLE = '''"""An example program: look with the wrist camera, log what Gemini points at. Run: ./robot run programs/example.py
'{"thing": "the frying pan"}'. run(robot, **args) gets the chefbot-v1 robot (docs/robot_api.md); return a dict
({"ok": ..., "reason": ...} and anything else you want back)."""

import cookkit as K


def run(robot, thing="the frying pan"):
    obs = K.look(robot, ("wrist", "pole"), tag="example")
    pts = K.gemini_points(robot, obs["cameras"]["wrist"], {"it": thing})
    p = pts["it"]
    return {"ok": p is not None, "reason": "seen" if p is not None else "not seen",
            "point_odom": None if p is None else [round(float(v), 3) for v in p]}
'''


def api_doc() -> str:
    from chefbot.interface import skill_api

    lines = ["# The robot API (chefbot-v1): what run(robot, ...) gets", "",
             "Every program and skill speaks this. Frames: `odom` (the run's: starts where the base is when the job starts), "
             "`root` (the arm's base, on the robot: x forward, y left, z up; act_arm rows are in it). Poses are 4x4.", ""]
    for name, fn in inspect.getmembers(skill_api.Robot, inspect.isfunction):
        if name.startswith("_"):
            continue
        sig = str(inspect.signature(fn)).replace("(self, ", "(").replace("(self)", "()")
        lines += [f"## robot.{name}{sig}", "", inspect.cleandoc(fn.__doc__ or ""), ""]
    return "\n".join(lines)


def kit_doc() -> str:
    src = KIT.read_text()
    tree = ast.parse(src)
    lines = ["# cookkit: the cooking skills' shared kit (`import cookkit as K` in a program)", "",
             "Constants and functions; read chefbot/skills/_cooking/cookkit.py for the code.", ""]
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id.isupper():
            seg = ast.get_source_segment(src, node)
            lines.append(f"- `{seg.splitlines()[0]}`")
        elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            args = ast.get_source_segment(src, node.args) or ""
            doc = " ".join((ast.get_docstring(node) or "").split())
            lines += ["", f"## K.{node.name}({args})", "", doc]
    return "\n".join(lines) + "\n"


def refresh_cli(ws: Path) -> None:
    """A restarted run: the current ./robot (the brief the agent read stays as it was)."""
    robot = Path(ws) / "robot"
    shutil.copy(HERE / "robot_cli.py", robot)
    robot.chmod(robot.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)


def make(ws: Path, goal: str, plan: Path | None = None) -> Path:
    ws = Path(ws)
    (ws / "programs").mkdir(parents=True, exist_ok=True)
    (ws / "docs").mkdir(exist_ok=True)
    robot = ws / "robot"
    shutil.copy(HERE / "robot_cli.py", robot)
    robot.chmod(robot.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
    brief = (HERE / "brief.md").read_text().replace("{GOAL}", goal.strip()).replace("{REPO}", str(REPO))
    (ws / "AGENTS.md").write_text(brief)
    (ws / "docs" / "robot_api.md").write_text(api_doc())
    (ws / "docs" / "cookkit.md").write_text(kit_doc())
    if plan is not None and Path(plan).exists():
        shutil.copy(plan, ws / "docs" / "recipe_plan.md")
    ex = ws / "programs" / "example.py"
    if not ex.exists():
        ex.write_text(EXAMPLE)
    return ws
