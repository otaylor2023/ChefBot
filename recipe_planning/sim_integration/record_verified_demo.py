"""Write sim_integration/verified_demo.json: the recipe variant that ran in RoboCasa and passed its final-state check,
read from that run's own files (start.json, end.json, job.yaml) and the recipe-agent conversation that produced it.

The UI's "Try verified demo recipe" shortcut reads this file. It is evidence about one run of one variant, not a
guarantee: the shortcut revalidates the recipe against the current setup and maps it again, and the run view says
whether today's mapping is the same variant (same fingerprint).

    python sim_integration/record_verified_demo.py <run folder> <session id>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from recipe_agent.robocasa_bridge import fingerprint  # noqa: E402
from recipe_agent.orchestrator import STATE_ROOT  # noqa: E402


def _plain(rule: str) -> str:
    return rule.replace("(cracked_)?", "").replace("(_\\d+)?", "")


def main(run: Path, sid: str) -> dict:
    start = json.loads((run / "start.json").read_text())
    end = json.loads((run / "end.json").read_text())
    job = yaml.safe_load((run / "job.yaml").read_text())
    src = job.get("source") or {}
    cid = src.get("candidate_id")
    d = STATE_ROOT / sid
    conv = json.loads((d / f"robocasa_{cid}.json").read_text())
    entry = next(r for r in json.loads((d / "robocasa_runs.json").read_text()) if r.get("run", "").endswith(run.name))
    st = json.loads((d / "state.json").read_text())
    rev = st.get("setup_current")
    setup = next((x for x in st.get("setups", []) if x["rev"] == rev), {})
    gt, tot = end.get("ground_truth") or {}, end.get("totals") or {}
    succ = (job.get("robocasa") or {}).get("success") or {}
    missing = set(gt.get("missing") or [])
    out = {
        "recipe": {"title": src.get("title"), "url": src.get("url"), "content_hash": src.get("content_hash"),
                   "candidate_id": cid},
        "variant": "adapted",
        "fingerprint": fingerprint(job),
        "job": job["name"],
        "adaptations": src.get("adaptations") or [],
        "as_published": {"compatible": conv["original"]["compatible"], "why_not": conv["original"]["why_not"]},
        "success_rule": succ,
        "run": run.name,
        "verified_at": run.name[:10],
        "verdict": {"success": gt.get("success"), "outcome": end.get("outcome"),
                    "checks": [{"rule": _plain(r), "ok": r not in missing} for r in succ.get("require") or []]
                    + [{"rule": "none of: " + ", ".join(_plain(f) for f in succ.get("forbid") or []),
                        "ok": not gt.get("forbidden_present")}],
                    "turns": tot.get("turns"), "sim_s": tot.get("sim_s"), "wall_s": tot.get("wall_s"),
                    "cost_usd": tot.get("cost_usd")},
        "tested_with": {
            "setup": f"example setup '{setup.get('base')}' loaded as revision {rev} of the conversation",
            "cook_profile": src.get("profile"),
            "simulator": f"RoboCasa {start['versions'].get('robocasa')}, robosuite {start['versions'].get('robosuite')}, "
                         f"MuJoCo {start['versions'].get('mujoco')}; kitchen layout {start.get('layout')}, style {start.get('style')}",
            "seed": start.get("seed"), "library": start.get("library"),
            "agent_model": (start.get("models") or {}).get("agent"), "judge_model": (start.get("models") or {}).get("judge"),
            "llm_cap_usd": entry.get("max_cost"), "code": start.get("git_commit"),
            "machine": "Batcomputer (headless EGL rendering)",
        },
        "source_session": sid,
    }
    (HERE / "verified_demo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]).resolve(), sys.argv[2]), indent=1)[:3000])
