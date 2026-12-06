"""Lessons across runs: what acting on things taught, kept in a file from one run to the next (procedural and
episodic memory, after MessyMem's interaction analyzer and BUMBLE's execution record, distilled by code, no LLM).

LEARNED BY DOING (context.py) keeps a run's failures per (tool, target id) and is lost when the run ends. Here the
same calls are counted per (skill, object kind, place kind): kinds, not instance ids (egg, not egg_2; counter, not
counter_3), so a lesson carries to another kitchen or layout. For each such key: tries, successes, failures by error
code, and what made it work after it failed (a different target, another instance of the same kind, or the calls
in between). Plus, kept apart:

    runs      each run's task, kitchen, outcome and where it got stuck (episodic)
    notes     what the agent wrote down itself (note_lesson)
    kitchens  per kitchen (env + layout): doors and burners as the robot left them at the end of its last run there

    run_agent --lessons lessons.json      # loaded at the start (if it exists), this run merged in at the end
    python -m chefbot.scripts.lessons build --runs runs/ --out lessons.json   # from past run logs, offline
    python -m chefbot.scripts.lessons digest lessons.json --about "egg fridge pan"

The planner gets a digest of the lessons about the request's things; the executor a LESSONS section in TASK STATE,
filtered to the plan's objects and size-capped; and two tools, recall_lessons(query) and note_lesson(text).
Ground truth is never read: only the agent's own tool results and its own outcome.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from chefbot.agent.world.map import label_of
from chefbot.interface.types import ToolResult

VERSION = 1
# The calls that act on a named target: what they teach is kept.
ACTS = ("align", "pick_up", "place", "open", "close", "turn_on", "turn_off", "lower_into", "pour")
# Calls whose target is where the held object goes (the object is what is held).
PUT = {"place", "lower_into", "pour"}
# Errors about naming or arguments, not about the kitchen or the robot's body: not lessons.
NOT_LESSONS = {"unknown_id", "not_visible", "invalid_arguments", "one_call_per_turn", "unknown_tool", "check_failed"}
# Calls that are not steps toward making a failed call work (looking, waiting, the plan's tools).
_QUIET = {"detect", "nearby", "wait", "get_status", "get_pose", "holding", "set_status", "complete", "set_timer",
          "cancel_timer", "watch", "recall_lessons", "note_lesson", "add_step", "skip_step"}  # fmt: skip
_CONTAINERS = {"fridge", "cabinet", "microwave", "drawer", "oven", "toaster", "pan", "pot", "bowl", "mug", "sink",
               "egg cracker", "dishwasher", "trash can"}  # fmt: skip
_WORLD_LINE = re.compile(r"^([\w ]+?): (on|in|inside) ([\w ]+)$")
MAX_NOTES = 200
_UNSET = object()
MAX_RUNS = 200


def kind_of(name: str | None) -> str:
    """An instance's kind: counter_2 -> counter, fridge handle_1 -> fridge, wooden_spoon -> wooden spoon."""
    if not name:
        return ""
    return label_of(str(name)).removesuffix(" handle").strip().lower()


def _base(where: str) -> str:
    """"pan on burner" -> "pan"."""
    return where.split(" on ", 1)[0]


def phrase(skill: str, obj: str, where: str) -> str:
    """A key in words: "pick_up egg from fridge", "place spoon on counter", "open fridge"."""
    if skill == "pick_up":
        return f"pick_up {obj}" + (f" from {where}" if where else "")
    if skill in PUT:
        prep = {"place": "in" if _base(where) in _CONTAINERS else "on", "lower_into": "into", "pour": "into"}[skill]
        return f"{skill} {obj or 'something'} {prep} {where}"
    if skill == "align":
        return f"align to {obj}" + (f" ({'in' if where in _CONTAINERS else 'on'} {where})" if where else "")
    return f"{skill} {obj}"


def _today() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d")


# -- one run: the recorder -------------------------------------------------------------------------------------


@dataclass
class _Pending:
    key: tuple[str, str, str]
    target: str
    since: int


@dataclass
class RunLessons:
    """What one run teaches, recorded call by call (live, from TaskState.record; offline, from a run log)."""

    task: str = ""
    kitchen: str = ""  # the kitchen's identity: "robocasa:2", "symbolic:default"
    stats: dict[tuple[str, str, str], dict] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    states: dict[str, str] = field(default_factory=dict)  # fixture -> state the robot left it in
    outcome: str | None = None
    summary: str = ""
    turns: int = 0
    stuck: str = ""  # where the run got stuck, if it did (the limit that stopped it)
    _held: str | None = None
    _where: dict[str, str] = field(default_factory=dict)  # object -> what it is on / in, as last known
    _pending: dict[tuple[str, str], dict[tuple, _Pending]] = field(default_factory=dict)
    _calls: list[str] = field(default_factory=list)
    _contents: dict[str, list[str]] = field(default_factory=dict)  # container -> what you put in it (for pour)
    _via: dict[str, list] = field(default_factory=dict)  # container -> (failed key, fix) a later pour may complete
    _provisional: dict[str, list] = field(default_factory=dict)  # object -> (pending, fix): put elsewhere after a failure
    _running: tuple | None = None  # a motion call still running when its tool returned: (tool, args, object)

    def seed_where(self, where: dict[str, str]) -> None:
        """Where things are at the start (the map's `in`, or the start world's "egg: inside fridge")."""
        self._where.update({k: v for k, v in where.items() if v})

    def observe(self, tool: str, args: dict, result: ToolResult, where: dict[str, str] | None = None,
                held: str | None | object = _UNSET) -> None:  # fmt: skip
        """One call and its result. `where` (live): the agent's belief of what each object is on / in, read after
        the call (used from the next call on, as the call's own effect has already been applied); `held`: what the
        agent holds after the call. Offline both are tracked from the calls themselves."""
        data = result.data if isinstance(result.data, dict) else {}
        if tool in ACTS and result.success and data.get("status") == "moving":
            self._running = (tool, dict(args), data.get("object"))  # woke before it ended: its result comes with wait
            self._calls.append(tool)
            return
        if tool == "wait" and self._running is not None and data.get("status") not in (None, "moving", "idle"):
            tool, args, obj = self._running  # the running call's own result
            self._running = None
            if obj and not self._held:
                self._held = obj
        elif tool in ACTS:
            self._running = None
        target = args.get("id")
        if tool in PUT and data.get("object") and not self._held:
            self._held = str(data["object"])
        if tool in ACTS and target and result.error not in NOT_LESSONS:
            self._count(tool, str(target), result)
        if result.success:
            if tool == "pick_up" and target:
                self._picked_again(str(target))
                self._held = str(target)
                self._where.pop(str(target), None)
            elif tool == "place" and target and self._held:
                self._where[self._held] = str(target)
                self._contents.setdefault(str(target), []).append(self._held)
                self._held = None
            elif tool == "pour" and target and self._held:
                self._poured(self._held, str(target))
            elif tool in ("open", "close", "turn_on", "turn_off") and target:
                name = str(target).replace(" handle", "")
                self.states[name] = {"open": "open", "close": "closed", "turn_on": "on", "turn_off": "off"}[tool]
        if where is not None:
            self._where.update({k: v for k, v in where.items() if v})
        if held is not _UNSET:
            self._held = held
        self._calls.append(tool)

    def _count(self, tool: str, target: str, result: ToolResult) -> None:
        if tool in PUT:
            obj, where = kind_of(self._held), self._place_kind(target)
        else:
            obj, where = kind_of(target), kind_of(self._where.get(target))
            if tool in ("open", "close", "turn_on", "turn_off"):
                where = ""
        key = (tool, obj, where)
        stat = self.stats.setdefault(key, {"n": 0, "ok": 0, "errors": {}, "fixes": {}})
        stat["n"] += 1
        who = (tool, obj if tool in PUT else kind_of(target))
        if not result.success:
            err = result.error or "failed"
            stat["errors"][err] = stat["errors"].get(err, 0) + 1
            self._pending.setdefault(who, {})[key] = _Pending(key, target, len(self._calls))
            return
        stat["ok"] += 1
        for pending in self._pending.pop(who, {}).values():  # what failed for this object before now worked
            if pending.key != key:  # it worked somewhere else
                fix = phrase(*key) if pending.key[2] != key[2] else f"a different {key[2] or key[1]}"
            elif pending.target != target:
                fix = f"a different {kind_of(target)}"
            else:
                between = [c for c in self._calls[pending.since + 1:] if c not in _QUIET and c != tool]
                fix = ("after " + ", ".join(dict.fromkeys(between))) if between else "retrying"
            fixes = self.stats[pending.key]["fixes"]
            fixes[fix] = fixes.get(fix, 0) + 1
            if tool == "place" and pending.key[2] != key[2]:
                # Put down somewhere else: the fix holds unless it is picked up again (parked, not done), and a pour
                # from a container may still take it where it failed to go.
                self._provisional.setdefault(str(self._held), []).append((pending, fix))
                if _base(key[2]) in _CONTAINERS:
                    self._via.setdefault(target, []).append((pending.key, fix))

    def _place_kind(self, target: str) -> str:
        """Where a put goes, by kind: "counter"; an object with what it stands on: "pan on burner" (the egg goes into
        a pan on the counter but not into one on a burner, in RoboCasa)."""
        holder = self._where.get(target)
        return f"{kind_of(target)} on {kind_of(holder)}" if holder else kind_of(target)

    def _picked_again(self, obj: str) -> None:
        """`obj` was put down elsewhere after a failure and is picked up again: that was parking it, not a fix."""
        for pending, fix in self._provisional.pop(obj, []):
            fixes = self.stats[pending.key]["fixes"]
            fixes[fix] = fixes.get(fix, 0) - 1
            if fixes[fix] <= 0:
                del fixes[fix]
            who = (pending.key[0], pending.key[1])
            self._pending.setdefault(who, {})[pending.key] = _Pending(pending.key, pending.target, len(self._calls))
            for container, entries in self._via.items():
                self._via[container] = [e for e in entries if e[0] != pending.key]

    def _poured(self, container: str, target: str) -> None:
        """What was put in `container` is now in `target`: a place into a `target` that failed for it worked this way."""
        where = _base(self._place_kind(target))
        for obj in self._contents.pop(container, []):
            self._where[obj] = target
            self._provisional.pop(obj, None)
        for key, first in self._via.pop(container, []):
            if _base(key[2]) != where:
                continue
            fixes = self.stats[key]["fixes"]
            fixes[first] -= 1  # it was the way there, not the fix
            if fixes[first] <= 0:
                del fixes[first]
            fix = f"place {key[1]} in {kind_of(container)}, then pour it into the {key[2]}"
            fixes[fix] = fixes.get(fix, 0) + 1

    def end(self, outcome: str, summary: str = "", turns: int = 0) -> None:
        self.outcome, self.summary, self.turns = outcome, " ".join(str(summary).split())[:160], turns
        if outcome == "limit_reached" and "max_consecutive_errors" in summary:
            self.stuck = summary.split("(", 1)[-1].rstrip(")")


# -- across runs: the store -------------------------------------------------------------------------------------


class LessonStore:
    """The lessons file: stats per (skill, object kind, place kind), runs, notes, kitchens."""

    def __init__(self, data: dict | None = None):
        data = data or {}
        self.stats: dict[tuple[str, str, str], dict] = {
            tuple(k.split("|")): v for k, v in (data.get("stats") or {}).items()}  # fmt: skip
        self.runs: list[dict] = list(data.get("runs") or [])
        self.notes: list[dict] = list(data.get("notes") or [])
        self.kitchens: dict[str, dict] = dict(data.get("kitchens") or {})

    # -- file -------------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path | None) -> "LessonStore":
        if path is None or not Path(path).exists() or not Path(path).read_text().strip():
            return cls()
        return cls(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return {"version": VERSION, "stats": {"|".join(k): v for k, v in sorted(self.stats.items())},
                "runs": self.runs[-MAX_RUNS:], "notes": self.notes[-MAX_NOTES:], "kitchens": self.kitchens}  # fmt: skip

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(self.to_dict(), indent=1))
        tmp.replace(path)

    @staticmethod
    def commit(path: str | Path, run: RunLessons) -> "LessonStore":
        """Merge one run into the file under a lock (runs in parallel may share a file): load, add, save."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _locked(path.with_suffix(path.suffix + ".lock")):
            store = LessonStore.load(path)
            store.add(run)
            store.save(path)
        return store

    # -- adding -----------------------------------------------------------------

    def add(self, run: RunLessons, date: str | None = None) -> None:
        date = date or _today()
        for key, s in run.stats.items():
            total = self.stats.setdefault(key, {"n": 0, "ok": 0, "errors": {}, "fixes": {}, "runs": 0})
            total["n"] += s["n"]
            total["ok"] += s["ok"]
            total["runs"] = total.get("runs", 0) + 1
            total["last"] = date
            for bucket in ("errors", "fixes"):
                for k, v in s[bucket].items():
                    total[bucket][k] = total[bucket].get(k, 0) + v
        failed = sorted(((k, s) for k, s in run.stats.items() if s["errors"]), key=lambda ks: -sum(ks[1]["errors"].values()))
        self.runs.append({"task": run.task, "kitchen": run.kitchen, "date": date, "outcome": run.outcome,
                          "turns": run.turns, "stuck": run.stuck, "summary": run.summary,
                          "failed": [_stat_text(k, s) for k, s in failed[:3]]})  # fmt: skip
        for text in run.notes:
            self.note(text, run.task, date)
        if run.kitchen and run.states:
            self.kitchens[run.kitchen] = {"states": dict(sorted(run.states.items())), "task": run.task, "date": date}

    def note(self, text: str, task: str = "", date: str | None = None) -> None:
        text = " ".join(str(text).split())[:300]
        if text and not any(n["text"] == text for n in self.notes):
            self.notes.append({"text": text, "task": task, "date": date or _today()})

    # -- reading ----------------------------------------------------------------

    def lines(self, about: str | None = None, kitchen: str | None = None, task: str | None = None,
              max_lines: int = 8, max_chars: int = 1200, include_ok: bool = True) -> list[str]:  # fmt: skip
        """The lessons worth showing, most useful first, within the caps. `about`: text whose words pick the
        relevant ones (a plan, a request, a query); None: all. `kitchen`: also how the last run there left it.
        `task`: also how the last runs of this task went."""
        words = _words(about) if about is not None else None

        def relevant(key) -> bool:  # about a thing the text names (the place alone is not enough: corn in a pan)
            return words is None or _mentions(words, key[1] or key[2])

        failed = [(k, s) for k, s in self.stats.items() if s["n"] > s["ok"] and relevant(k)]
        failed.sort(key=lambda ks: -_score(ks[1]))
        out = [_stat_text(k, s) for k, s in failed]
        if include_ok:  # reliable ones, briefly (what is safe to do): seen in 2+ runs, never failed
            good = sorted(((k, s) for k, s in self.stats.items()
                           if s["n"] == s["ok"] and s.get("runs", 1) >= 2 and relevant(k) and k[0] != "align"),
                          key=lambda ks: -ks[1]["n"])  # fmt: skip
            if good:
                out.append("reliable: " + "; ".join(f"{phrase(*k)} {s['ok']}/{s['n']}" for k, s in good[:4]))
        notes = [n for n in reversed(self.notes) if words is None or _words(n["text"]) & words]
        extra = [f"note ({n['task'] or 'run'}, {n['date']}): {n['text']}" for n in notes[:2]]
        if task:
            for r in [r for r in reversed(self.runs) if r["task"] == task][:1]:
                how = f"stuck on {r['stuck']}" if r.get("stuck") else (r.get("failed") or [""])[0]
                extra.append(f"last run of {task} ({r['date']}): {r['outcome']} after {r['turns']} turns"
                             + (f"; {how}" if how else ""))  # fmt: skip
        if kitchen and kitchen in self.kitchens:
            k = self.kitchens[kitchen]
            left = [f"{n} {v}" for n, v in k["states"].items() if v in ("open", "on")]
            if left:
                more = f" and {len(left) - 6} more" if len(left) > 6 else ""
                extra.append(f"the last run in this kitchen ({k['task']}, {k['date']}) left: {', '.join(left[:6])}{more}")
        # The notes and the episodes keep up to half the lines: the counts would otherwise crowd them out.
        room = max(0, max_lines - min(len(extra), max(1, max_lines // 2)))
        kept, size = [], 0
        for line in out[:room] + extra:
            if len(kept) >= max_lines or size + len(line) > max_chars:
                break
            kept.append(line)
            size += len(line)
        return kept

    def digest(self, about: str | None = None, kitchen: str | None = None, task: str | None = None,
               max_lines: int = 8, max_chars: int = 1200) -> str:  # fmt: skip
        return "\n".join(self.lines(about, kitchen, task, max_lines, max_chars))

    def recall(self, query: str, max_lines: int = 12) -> list[str]:
        """recall_lessons: everything matching the query's words (all, for an empty query)."""
        about = query if query and query.strip() else None
        lines = self.lines(about, max_lines=max_lines, max_chars=3000)
        if about is not None:  # runs whose text mentions it
            words = _words(about)
            for r in reversed(self.runs):
                if len(lines) >= max_lines:
                    break
                text = " ".join([r["task"], r.get("stuck") or "", *r.get("failed", [])])
                if _words(text) & words:
                    lines.append(f"run {r['task']} ({r['date']}, {r['kitchen']}): {r['outcome']}"
                                 + (f"; stuck on {r['stuck']}" if r.get("stuck") else "")
                                 + "".join(f"; {f}" for f in r.get("failed", [])[:2]))  # fmt: skip
        return lines


def _score(s: dict) -> float:
    """How much a failing key is worth showing: its failure rate, weighted by how often it failed."""
    import math

    fails = s["n"] - s["ok"]
    return fails / s["n"] * math.log1p(fails)


def _stat_text(key: tuple[str, str, str], s: dict) -> str:
    fails = s["n"] - s["ok"]
    errors = ", ".join(f"{e}" + (f" x{n}" if n > 1 else "") for e, n in sorted(s["errors"].items(), key=lambda en: -en[1]))
    text = f"{phrase(*key)}: failed {fails}/{s['n']} ({errors})"
    if s["fixes"]:
        fix, n = max(s["fixes"].items(), key=lambda fn: fn[1])
        text += f"; worked: {fix}" + (f" ({n}x)" if n > 1 else "")
    elif s["ok"] == 0:
        text += "; never worked"
    return text


_STOP = set("the a an and or of in on into onto to from for with by at it its is are was be not no do does this that "
            "then than there here put get take make use your you my me please".split())  # fmt: skip


def _words(text: str | None) -> set[str]:
    words = set(re.findall(r"[a-z]+", (text or "").replace("_", " ").lower())) - _STOP
    return words | {w[:-1] for w in words if w.endswith("s") and len(w) > 3}  # eggs -> egg


def _mentions(words: set[str], kind: str) -> bool:
    return all(w in words for w in kind.split())


@contextlib.contextmanager
def _locked(path: Path):
    import fcntl

    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


# -- the agent's tools ------------------------------------------------------------------------------------------


class LessonTools:
    """recall_lessons and note_lesson (chefbot/tools/memory): the owner "memory" of the registry."""

    def __init__(self, store: LessonStore, run: RunLessons):
        self.store, self.run = store, run

    def recall_lessons(self, query: str = "") -> ToolResult:
        lines = self.store.recall(query)
        if not lines:
            return ToolResult(True, None, f"No lessons about {query!r} from past runs." if query else "No lessons from past runs yet.",
                              {"lessons": []})  # fmt: skip
        return ToolResult(True, None, f"{len(lines)} lesson(s) from past runs.", {"lessons": lines})

    def note_lesson(self, text: str) -> ToolResult:
        text = " ".join(str(text).split())
        if not text:
            return ToolResult(False, "invalid_arguments", "note_lesson: the text is empty")
        if len(self.run.notes) >= 10:
            return ToolResult(False, "limit", "note_lesson: 10 notes already this run; keep the most useful ones short")
        self.run.notes.append(text[:300])
        return ToolResult(True, None, "Noted: future runs will see it.", {})


# -- offline: lessons from a run log ----------------------------------------------------------------------------


def kitchen_key(env: str | None, layout=None, kitchen: str | None = None) -> str:
    if env == "robocasa":
        return f"robocasa:{layout}"
    return f"{env or 'symbolic'}:{kitchen or 'default'}"


def replay(run_dir: str | Path) -> RunLessons | None:
    """The lessons of one past run, from its run.jsonl, start.json and end.json (None: not an agent run)."""
    run_dir = Path(run_dir)
    log = run_dir / "run.jsonl"
    if not log.exists():
        return None
    start = _json(run_dir / "start.json")
    env = start.get("env") or (start.get("session") or {}).get("env")
    task = start.get("task") or run_dir.name
    run = RunLessons(task=str(task), kitchen=kitchen_key(env, start.get("layout"), start.get("kitchen")))
    where = {}
    for line in start.get("world") or []:
        m = _WORLD_LINE.match(str(line))
        if m:
            where[m.group(1)] = m.group(3)
    run.seed_where(where)
    end_rec = None
    for raw in log.read_text().splitlines():
        try:
            r = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if r.get("kind") == "action":
            res = r.get("result") or {}
            data = r.get("data") if isinstance(r.get("data"), dict) else {}
            run.observe(r["tool"], r.get("args") or {}, ToolResult(bool(res.get("success")), res.get("error"), res.get("message") or "", data))
            run.turns = r.get("turn", run.turns)
        elif r.get("kind") == "run_end":
            end_rec = r
    if end_rec is not None:
        run.end(end_rec.get("outcome") or "", end_rec.get("summary") or "", end_rec.get("turn") or run.turns)
    elif (run_dir / "end.json").exists():
        end = _json(run_dir / "end.json")
        run.end(end.get("outcome") or "", end.get("summary") or "", run.turns)
    return run


def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def build(run_dirs: list[Path], env: str | None = None) -> tuple[LessonStore, int]:
    """A store from past runs, oldest first, each run once (copies under evals/, snapshots/, harbor/ count once).
    `env`: only that env's runs (one lessons file per env: the symbolic kitchen's failures are injected noise)."""
    store, seen, used = LessonStore(), set(), 0
    for run_dir in sorted(run_dirs, key=lambda p: p.name):
        if run_dir.name in seen:
            continue
        seen.add(run_dir.name)
        run = replay(run_dir)
        if run is None or not run.stats or (env and not run.kitchen.startswith(env + ":")):
            continue
        store.add(run, date=run_dir.name[:10] if re.match(r"\d{4}-\d\d-\d\d", run_dir.name) else None)
        used += 1
    return store, used


# -- live: one run's hook into the harness ----------------------------------------------------------------------


class LiveLessons:
    """A run's lessons: the store as past runs left it (read-only during the run: LESSONS shows past runs, LEARNED BY
    DOING this one), this run's recorder, and what TASK STATE and the planner show.

        lessons = LiveLessons.open(path, task, kitchen)
        session = AgentSession.build(..., lessons=lessons)   # TaskState records into it, the tools are offered
        lessons.close(outcome, summary, turns)              # merges this run into the file
    """

    def __init__(self, store: LessonStore, run: RunLessons, path: Path | None = None, max_lines: int = 6,
                 max_chars: int = 900):  # fmt: skip
        self.store, self.run, self.path = store, run, Path(path) if path is not None else None
        self.max_lines, self.max_chars = max_lines, max_chars
        self.tools = LessonTools(store, run)
        self.nav = None  # NavTools, set by the session: the agent's belief of where things are and what it holds

    @classmethod
    def open(cls, path: str | Path, task: str = "", kitchen: str = "") -> "LiveLessons":
        return cls(LessonStore.load(path), RunLessons(task=task, kitchen=kitchen), path)

    def attach(self, nav) -> None:
        self.nav = nav
        belief = getattr(nav, "kitchen", None)
        if belief is not None:
            self.run.seed_where({k: f.value for k, f in belief.where.items()})

    def observe(self, tool: str, args: dict, result: ToolResult) -> None:
        nav = self.nav
        if nav is None:
            self.run.observe(tool, args, result)
            return
        where = {k: f.value for k, f in nav.kitchen.where.items()} if getattr(nav, "kitchen", None) is not None else None
        held = nav.held["id"] if getattr(nav, "held", None) else None
        self.run.observe(tool, args, result, where=where, held=held)

    def section(self, about: str) -> list[str]:
        """TASK STATE's LESSONS: the past runs' lessons about the plan's things, capped."""
        lines = self.store.lines(about, self.run.kitchen, self.run.task, self.max_lines, self.max_chars)
        if not lines:
            return []
        return ["LESSONS FROM PAST RUNS (counts over kinds of things, and notes, from earlier runs; recall_lessons for more)",
                "  When a way of doing something keeps failing here, try what worked instead before trying it again.",
                *("  " + line for line in lines)]  # fmt: skip

    def planner_text(self, about: str) -> str:
        """For the planner: what past runs taught about the request's things (empty: nothing)."""
        return "\n".join(self.store.lines(about, self.run.kitchen, self.run.task, max_lines=8, max_chars=1200))

    def close(self, outcome: str, summary: str = "", turns: int = 0) -> LessonStore | None:
        """Merge this run into the file. Doors and burners as the robot left them come from its own belief."""
        self.run.end(outcome, summary, turns)
        belief = getattr(self.nav, "kitchen", None)
        if belief is not None:
            mine = {name: f.value for name, f in belief.states.items() if f.source == "you"}
            if mine:
                self.run.states = mine
        if self.path is None:
            self.store.add(self.run)
            return self.store
        return LessonStore.commit(self.path, self.run)
