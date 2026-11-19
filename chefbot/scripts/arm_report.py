"""Where the time and the force go in a real arm run, from onboard/collect/arm_record.py's recording (and, if given,
the run_real episode's folder for the model calls).

    python -m chefbot.scripts.arm_report REC.jsonl [--run runs/real/<skill>__<time>] [--png out.png]

The timeline is cut into phases from the arm's own data, so no clock needs syncing with the laptop:
    moving    some joint faster than 0.02 rad/s
    gripper   the fingers' width changing (faster than 2 mm/s)
    settling  still, but the controller's goal is still being changed (the laptop still commanding)
    waiting   still and the goal unchanged (a model call, the skill thinking, an Enter prompt, a pause)
Per move: how far the fingertips went, the peak speed, and how long the last centimetre took (the crawl in).
Force: the fingertips' force (N, arm base frame, z up) per still phase, its noise, and its change across the grasp
and the lift (holding m kg: f_z drops by ~9.8 m N).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from chefbot.interface.fr3 import flange

MOVE_RAD_S = 0.02
GRIP_M_S = 0.002
MIN_SEG_S = 0.15


def load(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("q") and len(r["q"]) == 7]
    if not rows:
        raise SystemExit(f"{path}: no arm samples (was the arm driver running?)")
    t = np.array([r["t"] for r in rows])
    q = np.array([r["q"] for r in rows])
    dq = np.array([r["dq"] if r.get("dq") else [0.0] * 7 for r in rows])
    goal = [tuple(r["goal"]) if r.get("goal") else None for r in rows]
    w = np.array([r["w"] if r.get("w") is not None else np.nan for r in rows])
    f = np.array([r["f"] if r.get("f") else [np.nan] * 3 for r in rows])
    fx = np.array([r["fx"][:3] if r.get("fx") else [np.nan] * 3 for r in rows])
    if np.isfinite(fx).any():  # Franka's own estimate is there: use it (ours stays in the file)
        print("force: Franka's estimate (O_F_ext_hat_K)")
        f = fx
    return {"t": t, "q": q, "dq": dq, "goal": goal, "w": w, "f": f, "ctl": [r.get("ctl") for r in rows],
            "gm": [r.get("gm") for r in rows], "gf": [r.get("gf") for r in rows]}


def tips_xyz(q: np.ndarray, tips_m: float) -> np.ndarray:
    out = np.empty((len(q), 3))
    for i, qi in enumerate(q):
        F = flange(qi)
        out[i] = F[:3, 3] + F[:3, 2] * tips_m
    return out


def labels(d: dict) -> list[str]:
    t, n = d["t"], len(d["t"])
    speed = np.abs(d["dq"]).max(axis=1)
    w = np.nan_to_num(d["w"], nan=0.0)
    wv = np.zeros(n)
    for i in range(n):  # width speed over ~0.1 s
        j = np.searchsorted(t, t[i] - 0.1)
        if t[i] - t[j] > 1e-3:
            wv[i] = abs(w[i] - w[j]) / (t[i] - t[j])
    gchg = np.zeros(n, bool)
    last_change = -1e9
    for i in range(1, n):
        if d["goal"][i] != d["goal"][i - 1]:
            last_change = t[i]
        gchg[i] = t[i] - last_change < 0.25
    out = []
    for i in range(n):
        if wv[i] > GRIP_M_S:
            out.append("gripper")
        elif speed[i] > MOVE_RAD_S:
            out.append("moving")
        elif gchg[i]:
            out.append("settling")
        else:
            out.append("waiting")
    return out


def segments(t: np.ndarray, lab: list[str]) -> list[list]:
    segs = []
    for i, l in enumerate(lab):
        if segs and segs[-1][0] == l:
            segs[-1][2] = i
        else:
            segs.append([l, i, i])
    changed = True
    while changed and len(segs) > 1:  # fold short segments into the longer neighbour
        changed = False
        for k, (l, a, b) in enumerate(segs):
            if t[b] - t[a] < MIN_SEG_S:
                nb = [segs[j] for j in (k - 1, k + 1) if 0 <= j < len(segs)]
                tgt = max(nb, key=lambda s: t[s[2]] - t[s[1]])
                tgt[1], tgt[2] = min(tgt[1], a), max(tgt[2], b)
                del segs[k]
                changed = True
                break
        merged = []
        for s in segs:
            if merged and merged[-1][0] == s[0]:
                merged[-1][2] = s[2]
            else:
                merged.append(s)
        segs = merged
    return segs


def report(d: dict, tips_m: float, run: Path | None) -> tuple[list, np.ndarray, list]:
    t = d["t"]
    t0 = t[0]
    lab = labels(d)
    segs = segments(t, lab)
    xyz = tips_xyz(d["q"], tips_m)
    total = t[-1] - t0
    print(f"recording: {total:.1f} s, {len(t)} samples (~{len(t) / max(total, 1e-9):.0f} lines/s written)")

    # goal updates: how often the laptop's commands arrive
    ch = [t[i] for i in range(1, len(t)) if d["goal"][i] != d["goal"][i - 1] and d["goal"][i] is not None]
    if len(ch) > 2:
        iv = np.diff(ch)
        busy = iv[iv < 1.0]
        print(f"joint goal changed {len(ch)} times; while commanding: median every {np.median(busy) * 1000:.0f} ms "
              f"({1 / np.median(busy):.1f} Hz), 95th pct {np.percentile(busy, 95) * 1000:.0f} ms; "
              f"gaps 0.25-1 s (link stalls or slow steps): {int(((iv > 0.25) & (iv < 1.0)).sum())}")

    print(f"\n{'start':>7} {'dur s':>6}  phase     detail")
    rows = []
    for l, a, b in segs:
        dur = t[b] - t[a]
        det = ""
        if l == "moving":
            path = float(np.linalg.norm(np.diff(xyz[a:b + 1], axis=0), axis=1).sum())
            v = np.linalg.norm(np.diff(xyz[a:b + 1], axis=0), axis=1) / np.maximum(np.diff(t[a:b + 1]), 1e-4)
            far = np.linalg.norm(xyz[a:b + 1] - xyz[b], axis=1)
            idx = np.where(far > 0.01)[0]
            crawl = t[b] - t[a + idx[-1] + 1] if len(idx) and idx[-1] + 1 <= b - a else 0.0
            jmax = float(np.abs(d["dq"][a:b + 1]).max())
            det = (f"tips {path * 100:5.1f} cm, peak {np.percentile(v, 98) * 100:4.1f} cm/s, joint peak {jmax:.2f} rad/s, "
                   f"last 1 cm took {crawl:.1f} s")
        elif l == "gripper":
            det = f"width {d['w'][a] * 1000:.1f} -> {d['w'][b] * 1000:.1f} mm"
        if l in ("waiting", "settling"):
            fm = np.nanmedian(d["f"][a:b + 1], axis=0)
            fs = np.nanstd(d["f"][a:b + 1], axis=0)
            det = f"F tips [{fm[0]:6.1f} {fm[1]:6.1f} {fm[2]:6.1f}] N  noise {np.nanmax(fs):.2f} N"
        rows.append((l, t[a] - t0, dur, det))
        print(f"{t[a] - t0:7.1f} {dur:6.1f}  {l:9s} {det}")

    print("\ntime by phase:")
    for l in ("moving", "settling", "waiting", "gripper"):
        s = sum(r[2] for r in rows if r[0] == l)
        print(f"  {l:9s} {s:6.1f} s  {100 * s / max(total, 1e-9):4.0f} %")

    # force across the grasp: the still phase before the first gripper phase vs the last still phase after it
    gi = [k for k, s in enumerate(segs) if s[0] == "gripper"]
    still = [k for k, s in enumerate(segs) if s[0] in ("waiting", "settling")]
    if gi:
        before = [k for k in still if k < gi[0]]
        after = [k for k in still if k > gi[-1]]
        if before and after:
            fb = np.nanmedian(d["f"][segs[before[-1]][1]:segs[before[-1]][2] + 1], axis=0)
            fa = np.nanmedian(d["f"][segs[after[-1]][1]:segs[after[-1]][2] + 1], axis=0)
            dz = fa[2] - fb[2]
            print(f"\nforce before the grasp {np.round(fb, 1).tolist()} N, at the end {np.round(fa, 1).tolist()} N: "
                  f"f_z changed {dz:+.1f} N (~{-dz / 9.81 * 1000:.0f} g if that is a held weight; different poses also "
                  f"shift it by the sensors' offsets)")
    noise = [np.nanstd(d["f"][a:b + 1, 2]) for l, a, b in segs if l == "waiting" and t[b] - t[a] > 1.0]
    if noise:
        print(f"f_z noise while still: median {np.median(noise):.2f} N (a weight under ~3x this is not measurable)")
    peak = np.nanmax(np.linalg.norm(d["f"], axis=1))
    print(f"largest |F| at the fingertips seen: {peak:.1f} N (includes inertia while moving)")

    if run:
        calls = [json.loads(l) for l in (run / "calls.jsonl").read_text().splitlines() if l.strip()] if (run / "calls.jsonl").exists() else []
        if calls:
            print(f"\nskill's calls ({run.name}):")
            by = {}
            for c in calls:
                by.setdefault(c["op"], []).append(c["dt_s"])
            for op, v in sorted(by.items(), key=lambda kv: -sum(kv[1])):
                print(f"  {op:12s} x{len(v):3d}  total {sum(v):6.1f} s  max {max(v):5.1f} s")
        res = run / "result.json"
        if res.exists():
            r = json.loads(res.read_text())
            keep = {k: r[k] for k in ("ok", "reason", "wall_s", "returned", "clock") if k in r}
            print(f"  result: {json.dumps(keep)[:600]}")
    return segs, xyz, lab


def plot(d: dict, segs: list, xyz: np.ndarray, png: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(no matplotlib: no plot)")
        return
    t = d["t"] - d["t"][0]
    colors = {"moving": "#9ecae1", "settling": "#fdd0a2", "waiting": "#e0e0e0", "gripper": "#c7e9c0"}
    fig, ax = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
    ax[0].plot(t, np.abs(d["dq"]).max(axis=1), lw=0.8)
    ax[0].set_ylabel("fastest joint\nrad/s")
    ax[1].plot(t, xyz[:, 2], lw=0.8)
    ax[1].set_ylabel("fingertips z\nm (arm base)")
    ax[2].plot(t, d["w"] * 1000, lw=0.8)
    ax[2].set_ylabel("gripper\nwidth mm")
    for i, c in enumerate("xyz"):
        ax[3].plot(t, d["f"][:, i], lw=0.7, label=f"F{c}")
    ax[3].set_ylabel("force at tips\nN")
    ax[3].legend(loc="upper right", fontsize=8)
    ax[3].set_xlabel("s")
    for l, a, b in segs:
        for x in ax:
            x.axvspan(t[a], t[b], color=colors[l], alpha=0.5, lw=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.5) for c in colors.values()]
    fig.legend(handles, colors.keys(), loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(png, dpi=110)
    print(f"plot: {png}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rec", type=Path)
    ap.add_argument("--run", type=Path, help="the run_real episode folder (calls.jsonl, result.json)")
    ap.add_argument("--tips", type=float, default=0.148)
    ap.add_argument("--png", type=Path)
    a = ap.parse_args()
    d = load(a.rec)
    segs, xyz, _ = report(d, a.tips, a.run)
    plot(d, segs, xyz, a.png or a.rec.with_suffix(".png"))


if __name__ == "__main__":
    main()
