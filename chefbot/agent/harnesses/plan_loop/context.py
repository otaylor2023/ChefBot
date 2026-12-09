"""Each turn's messages (AGENT_SPEC §9).

    [1] system prompt     static for the run
    [2] tool schemas      static, passed alongside (not a message)
    [3] rolling window    the last N tool calls with their results and reasoning
    [4] task state        always the last message; only the newest copy is kept

[1] and [2] never change within a run, so providers can cache them. The task
state is built from the agent's own records only: the plan, timers and monitors,
the latest perception, what the robot reports. Never from the Observer.
"""

from __future__ import annotations

import json
from pathlib import Path

from chefbot.agent.harnesses.plan_loop.perception import Perception
from chefbot.agent.plan.model import ACTIVE, DONE, FAILED, PAUSED, PAUSING, PENDING, SKIPPED, WAITING
from chefbot.agent.plan.store import PlanStore
from chefbot.agent.world.belief import band
from chefbot.agent.world.kitchen import SEEN, TOLD, YOU
from chefbot.agent.world.map import label_of, named_in
from chefbot.interface.types import MotionStatus, ToolResult

# The agent's prompts folder (agent.yaml `prompts:`); with none given, the default agent's.
PROMPTS_DIR = Path(__file__).resolve().parents[3] / "agents" / "kitchen_planner" / "prompts"
# Extra sections, included when the registry offers their tools.
PROMPT_SECTIONS = {"stir": "handheld.md", "pour": "handheld.md", "squeeze": "trigger_tools.md", "crack": "eggs.md",
                   "cut": "abstract.md", "add_ingredient": "abstract.md", "drain": "abstract.md"}


def system_prompt(tool_names: set[str], prompts_dir: Path | None = None, narrate: bool = False) -> str:
    """The system prompt for a run: the base (system.md) plus a section for each kind of tool offered, and with
    `narrate` narrate.md (say what you are doing and why before each call: for someone watching the run)."""
    prompts_dir = Path(prompts_dir or PROMPTS_DIR)
    text = (prompts_dir / "system.md").read_text()
    for name in dict.fromkeys(f for tool, f in PROMPT_SECTIONS.items() if tool in tool_names):
        text += (prompts_dir / name).read_text()
    if narrate:
        text += (prompts_dir / "narrate.md").read_text()
    return text
REPROMPT = "Respond with exactly one tool call."


class ContextBuilder:
    def __init__(self, system_prompt: str, window_n: int = 8, cache: bool = True):
        # Marked for prompt caching (Anthropic via OpenRouter): tools + system prompt are the static prefix.
        content = [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}] if cache else system_prompt
        self._system = {"role": "system", "content": content}
        self._window_n = window_n
        self._turns: list[list[dict]] = []  # each: assistant message (+ tool result or re-prompt)
        self._turn_ids: list[int | None] = []  # the agent-loop turn each one came from (trajectory, viewer)
        self._kept_before: list[int | None] = []

    def add_turn(self, messages: list[dict], turn: int | None = None) -> None:
        self._turns.append(messages)
        self._turn_ids.append(turn)

    def build(self, task_state: str) -> list[dict]:
        window = [m for turn in self._turns[-self._window_n :] for m in turn]
        return [self._system, *window, {"role": "user", "content": task_state}]

    def describe(self, messages: list[dict]) -> dict:
        """What the last build() sent, for the trajectory: the parts' sizes in characters, the earlier turns kept in
        the window, and the ones that dropped out of it since the previous build (the agent no longer sees them)."""
        kept = self._turn_ids[-self._window_n :] if self._window_n else []
        dropped = [t for t in self._kept_before if t not in kept]
        self._kept_before = list(kept)

        def chars(m: dict) -> int:
            c = m.get("content")
            text = c if isinstance(c, str) else "".join(x.get("text", "") for x in (c or []) if isinstance(x, dict))
            return len(text) + sum(len(json.dumps(tc)) for tc in m.get("tool_calls") or [])

        return {"system_chars": chars(messages[0]), "window_chars": sum(chars(m) for m in messages[1:-1]),
                "task_state_chars": chars(messages[-1]), "messages": len(messages), "window_turns": kept,
                "window_n": self._window_n, "dropped_turns": dropped}  # fmt: skip


def tool_message(call_id: str, result: ToolResult) -> dict:
    """A tool result as the model sees it."""
    body = {"success": result.success, "error": result.error, "message": result.message}
    if result.data:
        body["data"] = result.data
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(body, default=str)}


class TaskState:
    """Renders [4]. `bus` is the EventBus (for timers and monitors), `nav` the
    NavTools (what is held), `robot` the RobotAPI (motion status, pose)."""

    def __init__(self, store: PlanStore, bus, perception: Perception, nav, robot, world_map, clock, time_tools=None,
                 offered: set[str] | None = None, kitchen_view: str = "relevant", kitchen_max_chars: int | None = 2500):  # fmt: skip
        """offered: the tools the agent is offered (None: all). PERCEPTION shows only with detect or nearby among
        them, KITCHEN only with something on the map (the real robot's chefbot-v1 session has neither).
        kitchen_view: "relevant" (KITCHEN shows the objects the current steps need, the rest summed up) or "full"
        (every object); kitchen_max_chars caps the block (None: no cap)."""
        self._kitchen_view, self._kitchen_max_chars = kitchen_view, kitchen_max_chars
        self._store, self._bus, self._perception = store, bus, perception
        self._offered = offered
        self._nav, self._robot, self._map, self._clock = nav, robot, world_map, clock
        self._time = time_tools
        # Unproductive calls over the whole run (the window only keeps the last few):
        # key -> [count, last time, what happened].
        self._fruitless: dict[str, list] = {}
        # go_to visits since the last progress (a pick_up, place, open/close, turn on/off or completed step).
        self._visits: dict[str, int] = {}
        # What acting on things taught (MessyMem's interaction analyzer): per (tool, target), the failures and what
        # made it work. Kept for the whole run, so it outlives the window.
        self._learned: dict[tuple[str, str], dict] = {}
        self._calls: list[str] = []
        # Abstract actions this run did (cut / add_ingredient): state only, nothing to see, so the agent's own record
        # is the only way it knows them once the call leaves the window (8 Dec: butter added three times).
        self._abstract: list[tuple[float, str, dict]] = []
        # Lessons across runs (agent/memory/lessons.py LiveLessons, run_agent --lessons): None without a lessons file.
        self.lessons = None

    def record(self, tool: str, args: dict, result: ToolResult) -> None:
        """After every tool call: count calls that got nowhere, so loops show up in the task state; and learn from
        acting on things (what failed on what, and what made it work)."""
        self._learn(tool, args, result)
        if result.success and tool in ("cut", "add_ingredient", "drain"):
            self._abstract.append((self._clock.now(), tool, dict(args)))
        if self.lessons is not None:
            self.lessons.observe(tool, args, result)
        if result.success and tool in _PROGRESS:
            self._visits.clear()
        elif result.success and tool == "go_to":
            self._visits[args.get("place", "?")] = self._visits.get(args.get("place", "?"), 0) + 1
        call = f"{tool}({', '.join(f'{k}={json.dumps(v)}' for k, v in args.items() if k != 'wait')})"
        if not result.success:
            outcome = f"failed: {result.error}"
        elif tool == "detect" and not result.data.get("detections"):
            outcome = "found nothing"
        else:
            # Progress resets the count of the same call (e.g. a detect that now finds something).
            self._fruitless.pop(call, None)
            return
        entry = self._fruitless.setdefault(call, [0, 0.0, outcome])
        entry[0] += 1
        entry[1], entry[2] = self._clock.now(), outcome

    def _learn(self, tool: str, args: dict, result: ToolResult) -> None:
        target = args.get("id")
        if tool in _LEARN_FROM and target:
            entry = self._learned.get((tool, target))
            if not result.success:
                entry = self._learned.setdefault((tool, target), {"fails": [], "worked_after": None, "since": len(self._calls)})
                entry["fails"].append(result.error)
                entry["worked_after"], entry["since"] = None, len(self._calls)
            elif entry is not None and entry["worked_after"] is None:
                between = [c for c in self._calls[entry["since"] + 1:] if c != tool]
                entry["worked_after"] = ", ".join(dict.fromkeys(between)) or "trying again"
            if entry is not None:
                entry["t"] = self._clock.now()
        self._calls.append(tool)

    def _learned_lines(self) -> list[str]:
        rows = sorted(self._learned.items(), key=lambda kv: -kv[1]["t"])[:8]
        lines = []
        for (tool, target), e in rows:
            counts = ", ".join(f"{err} {e['fails'].count(err)}x" for err in dict.fromkeys(e["fails"]))
            then = f"; then it worked after {e['worked_after']}" if e["worked_after"] else "; not solved yet"
            lines.append(f"  {tool} {target}: {counts}{then}")
        return lines

    def _abstract_lines(self) -> list[str]:
        cuts = [f"  cut {a.get('id')} ({a.get('style')})" for _, t, a in self._abstract if t == "cut"]
        added: dict[tuple, float] = {}
        for _, t, a in self._abstract:
            if t == "add_ingredient":
                k = (a.get("item"), a.get("unit"), a.get("into"))
                added[k] = added.get(k, 0.0) + float(a.get("amount") or 0)
        drains = [f"  drained {a.get('id')} into {a.get('into')}" for _, t, a in self._abstract if t == "drain"]
        return cuts + [f"  added {amt:g} {unit} of {item} into {into}" for (item, unit, into), amt in added.items()] + drains

    def render(self, events: list) -> str:
        plan = self._store.live
        lines = ["TASK STATE", "", f"GOAL: {plan.goal}", "", "PLAN"]
        next_pending = self._next_pending()
        for step in plan.steps:
            lines += self._step_lines(step, step.status in (ACTIVE, WAITING, PAUSING) or step.id == next_pending)
        lines += ["", "NOW", *("  " + line for line in self._now_lines())]
        if self._offered is None or self._offered & {"detect", "nearby"}:
            lines += ["", self._perception.block(self._robot.get_base_pose(), held=self._held_id())]
        missing = getattr(self._nav, "not_found", {})
        if missing:
            lines.append("  not where the map says: " + ", ".join(
                f"{name} (map: {self._map.get(name).inside if self._map.get(name) else '?'}; looked {n}x)"
                for name, n in missing.items()))  # fmt: skip
        searched = getattr(self._nav, "searched", {})
        if searched:
            places = [e.name for e in self._map.list() if e.kind == "fixture" and e.label != "burner"]
            lines += ["", "SEARCHING (asked detect for it, not found)"]
            for label, looked in searched.items():
                left = [p for p in places if p not in looked]
                lines.append(f"  {label}: looked near {', '.join(sorted(looked)) or 'nowhere yet'} · "
                             + (f"not yet: {', '.join(left)}" if left else "looked everywhere on the map"))  # fmt: skip
        repeated = [(k, v) for k, v in self._fruitless.items() if v[0] >= 3]
        circling = [(p, n) for p, n in self._visits.items() if n >= 3]
        if repeated or circling:
            lines += ["", "REPEATED WITHOUT PROGRESS (whole run)"]
            for call, (count, last, outcome) in sorted(repeated, key=lambda kv: -kv[1][0])[:6]:
                lines.append(f"  {call} {outcome} x{count}, last {_duration(self._clock.now() - last)} ago")
            if circling:
                lines.append("  went to " + ", ".join(f"{p} {n}x" for p, n in sorted(circling, key=lambda pn: -pn[1]))
                             + " since your last progress (pick_up, place, open/close, turn on/off, complete)")  # fmt: skip
        if self._abstract:
            lines += ["", "ABSTRACT ACTIONS YOU HAVE DONE (whole run; state only, nothing to see: do not repeat one "
                          "unless the recipe asks for more)", *self._abstract_lines()]
        learned = self._learned_lines()
        if learned:
            lines += ["", "LEARNED BY DOING (whole run: what failed on what, and what made it work)", *learned]
        lessons = self.lessons.section(self.plan_words()) if self.lessons is not None else []
        if lessons:  # past runs' lessons about this plan's things
            lines += ["", *lessons]
        if self._map.list():  # the KITCHEN map: nothing to show without one (its holding is in NOW)
            lines += ["", *self._kitchen_lines(self._focus(), self._kitchen_max_chars)]
        lines += ["", "EVENTS SINCE LAST TURN"]
        lines += [f"  [{e.kind}] {e.message}" for e in events] or ["  none"]
        return "\n".join(lines)

    def plan_words(self) -> str:
        """The plan's text (goal, steps, what is held): what the LESSONS shown are about."""
        plan = self._store.live
        parts = [plan.goal, self._held_id() or ""]
        for step in plan.steps:
            parts += [step.goal, step.done_when or "", step.hint or ""]
        return " ".join(parts)

    def _step_lines(self, step, show_done_when: bool) -> list[str]:
        head = f"  {step.id:<4}{step.status:<10}{step.goal}"
        if step.added_because:
            head += f"   [added: {step.added_because}]"
        if step.status == PENDING and step.depends_on:
            head += "   depends: " + ", ".join(step.depends_on)
        detail = []
        if step.status == DONE and step.log:
            detail.append(f"log: {step.log}")
        if step.status in (FAILED, SKIPPED) and step.reason:
            detail.append(f"reason: {step.reason}")
        if step.status == PAUSED:
            resume = next((n for n in reversed(step.notes) if n.startswith("resume:")), None)
            if resume:
                detail.append(resume)
        if show_done_when:
            detail.append(f"done_when: {step.done_when}")
        if step.status in (ACTIVE, WAITING, PAUSING, PAUSED):
            done = [n.removeprefix("did: ") for n in step.notes if n.startswith("did:")]
            if done:
                detail.append("done so far: " + "; ".join(done[-4:]) + (f" (+{len(done) - 4} earlier)" if len(done) > 4 else ""))
            tried = [n.removeprefix("tried: ") for n in step.notes if n.startswith("tried:")]
            if tried:
                detail.append("failed so far: " + "; ".join(tried[-3:]) + (f" (+{len(tried) - 3} earlier)" if len(tried) > 3 else ""))
            refusals = [n for n in step.notes if n.startswith("check failed:")]
            if len(refusals) >= 2:
                detail.append(f"the check refused complete {len(refusals)}x for this step")
        if step.hint and step.status in (PENDING, ACTIVE):
            detail.append(f"hint: {step.hint}")
        if getattr(step, "deadline", None) and step.status not in (DONE, SKIPPED, FAILED):
            detail.append(f"deadline: too late once {step.deadline} (you are warned before it)")
        extras = []
        if step.status in (WAITING, ACTIVE, PAUSING):
            since = self._since(step.id, step.status)
            if since is not None:
                extras.append(f"{step.status} {_duration(since)}")
        extras += [self._timer(t) for t in self._bus.timers.values() if t.step_id == step.id]
        if step.status not in (DONE, SKIPPED, FAILED):
            fired = self._went_off(step.id)
            extras += fired
            unwatched = step.id not in self._bus.monitors and not any(t.step_id == step.id for t in self._bus.timers.values())
            if step.status == WAITING and unwatched and not fired:
                extras.append("NO TIMER OR MONITOR: nothing will tell you when it is ready")
        monitor = self._bus.monitors.get(step.id)
        if monitor is not None:
            extras.append(f"monitor every {_duration(monitor.every_s)}")
        if step.status in (ACTIVE, WAITING, PAUSING):
            failed = next((n for n in reversed(step.notes) if n.startswith("check failed:")), None)
            if failed:
                extras.append(failed)
        if extras:
            detail.append(" · ".join(extras))
        return [head] + [" " * 16 + d for d in detail]

    # -- KITCHEN: the map as a list of places and what is on / in them ---------------

    def kitchen_text(self) -> str:
        """The KITCHEN block alone, for the planner: it plans the whole recipe, so the whole map (with how sure of
        each object), folded only past PLANNER_KITCHEN_CHARS."""
        return "\n".join(self._kitchen_lines(None, PLANNER_KITCHEN_CHARS))

    def _focus(self) -> set[str] | None:
        """The map names the plan needs now: objects and fixtures named in the goal and in the active, waiting,
        paused and next pending steps (their goal, done_when, hint). None: show everything (no plan yet, steps that
        name no object, or the whole map was asked for)."""
        if self._kitchen_view != "relevant" or not self._store.live.steps:
            return None
        steps = self._store.live.steps
        now_steps = [st for st in steps if st.status in (ACTIVE, WAITING, PAUSING, PAUSED)]
        upcoming = [st for st in steps if st.status == PENDING][:FOCUS_PENDING]
        text = " ".join([self._store.live.goal] + [f"{st.goal} {st.done_when} {st.hint or ''}" for st in now_steps + upcoming])
        named = named_in(text, self._map.list())
        # Steps that name no object at all ("get the ingredients"): the whole map, rather than none of it.
        return named if any(self._map.get(n).kind == "object" for n in named) else None

    def _kitchen_lines(self, focus: set[str] | None = None, max_chars: int | None = None) -> list[str]:
        """KITCHEN. focus None: every object. Otherwise only the objects the plan needs now (focus), their
        holders and contents, what you hold, and the latest changes; the rest summed up in one line. Places are
        all listed (they are where go_to goes); those with nothing to show share one line."""
        nav, belief, now = self._nav, self._nav.kitchen, self._clock.now()
        gone = nav.missing()
        entries = [e for e in self._map.list() if e.name not in gone]
        fixtures = [e for e in entries if e.kind == "fixture"]
        holder_of = {e.name: (belief.where[e.name].value if e.name in belief.where else e.inside)
                     for e in entries if e.kind == "object"}  # fmt: skip
        held_id = self._held_id()
        if held_id:  # what is in the held tool is off the map but still known
            for obj in nav.held_contents(held_id):
                holder_of.setdefault(obj, belief.where[obj].value)
        children: dict[str, list[str]] = {}
        for obj, holder in holder_of.items():
            children.setdefault(holder or "", []).append(obj)
        conf_of = getattr(nav, "confidence", None)

        # Which objects to show, most needed first (the size cap drops from the end).
        if focus is None:
            ranked = list(holder_of)
        else:
            needed = [o for o in holder_of if o in focus]
            if held_id:
                needed = [held_id, *nav.held_contents(held_id), *needed]
            chain = []
            for obj in needed:  # what they sit in or on (the egg's bowl), and what is in them (the pan's oil)
                holder, hops = holder_of.get(obj), 0
                while holder in holder_of and hops < 4:
                    chain.append(holder)
                    holder, hops = holder_of.get(holder), hops + 1
                chain += children.get(obj, [])
            # What you just put somewhere (or were told): a first sighting is not a change (detect reports it).
            recent = sorted((o for o, f in belief.where.items() if f.source in (YOU, TOLD) and o in holder_of
                             and now - f.t <= RECENT_S), key=lambda o: -belief.where[o].t)[:RECENT_N]  # fmt: skip
            ranked = list(dict.fromkeys(needed + chain + recent))
        shown = set(ranked)

        def obj_text(obj: str, depth: int = 0) -> str:
            text = obj + self._belief_tag(obj, belief.where.get(obj), conf_of, now)
            inner = [o for o in children.get(obj, []) if o in shown]
            if inner and depth < 3:
                text += " · " + ("inside" if label_of(obj) in _CONTAINERS else "on") + ": "
                text += ", ".join(obj_text(o, depth + 1) for o in inner)
            return text

        def contents(place: str) -> str:
            here = children.get(place, [])
            text = ", ".join(obj_text(o) for o in here if o in shown)
            hidden = sum(1 for o in here if o not in shown)
            if hidden:
                text += (", " if text else "") + f"+{hidden} other"
            return text

        def fixture_text(name: str) -> str:
            text = name
            fact = belief.states.get(name)
            if fact is not None:
                ago = _duration(now - fact.t)
                text += (f" ({_DID[fact.value]} by you {ago} ago)" if fact.source == YOU
                         else f" (seen {fact.value} {ago} ago)")  # fmt: skip
            elif label_of(name) in _OPENABLE:
                text += " (not opened yet)"
            return text

        def render() -> list[str]:
            use = getattr(nav, "tool_use", {})
            how = [f"lowered into {use['lowered_into']}"] if use.get("lowered_into") else []
            how += ["squeezed"] if use.get("squeezing") else []
            holding = (obj_text(held_id) + (f"   [{', '.join(how)}]" if how else "")) if held_id else "nothing"
            head = ("KITCHEN  (what you know: from the map, and from what you have seen and done;"
                    " go_to an object's own name to stand in front of it)") if focus is None else \
                   ("KITCHEN  (what the current steps need, as you know it: from the map, and from what you have seen"
                    " and done; go_to an object's own name to stand in front of it)")  # fmt: skip
            lines = [head, f"  holding: {holding}"]
            burners = [f for f in fixtures if f.label == "burner"]
            quiet = []
            for fixture in fixtures:
                if fixture.label == "burner":
                    continue
                stuff = contents(fixture.name)
                parts = burners if fixture.label == "stove" else []
                state = belief.states.get(fixture.name)
                if focus is None:
                    plain = not stuff and not parts and state is None and label_of(fixture.name) not in _OPENABLE
                else:  # a place the steps do not name, with nothing to show and no door left open: one line
                    busy = any(o in shown for o in children.get(fixture.name, [])) or (
                        state is not None and (state.value in ("open", "on") or state.source == YOU))
                    plain = not busy and fixture.name not in focus and not (parts and any(
                        b.name in focus or any(o in shown for o in children.get(b.name, []))
                        or (belief.states.get(b.name) is not None and belief.states[b.name].value == "on") for b in parts))  # fmt: skip
                if plain:
                    quiet.append(fixture.name + (f" ({stuff})" if stuff else ""))
                    continue
                lines.append(_row("  ", fixture_text(fixture.name), stuff))
                idle = []
                for burner in parts:
                    stuff_b = contents(burner.name)
                    fact = belief.states.get(burner.name)
                    if (stuff_b and (focus is None or any(o in shown for o in children.get(burner.name, [])))) or \
                            (fact is not None and fact.value == "on"):
                        lines.append(_row("    ", fixture_text(burner.name), stuff_b))
                    else:
                        idle.append(burner.name + (f" ({stuff_b})" if stuff_b else ""))
                if idle:
                    lines.append("    " + ", ".join(idle) + "   (off" + (", nothing on them)" if focus is None else ")"))
            if burners and not any(f.label == "stove" for f in fixtures):
                lines.append("  " + ", ".join(fixture_text(b.name) for b in burners))
            if quiet:
                lines.append("  " + ", ".join(quiet) + ("   (nothing known on them)" if focus is None else "   (nothing the steps need)"))
            others = [n for n in belief.states if self._map.get(n) is None]  # doors not on the map (cabinets)
            if others:
                lines.append("  other doors: " + ", ".join(fixture_text(n) for n in others))
            known = {f.name for f in fixtures} | set(holder_of) | {"", held_id}
            stray = [o for o, h in holder_of.items() if h not in known and o in shown]
            if stray:
                lines.append("  elsewhere: " + ", ".join(obj_text(o) for o in stray))
            if gone:
                lines.append("  missing: " + ", ".join(
                    f"{n} (map said {self._map.get(n).inside if self._map.get(n) else '?'}; not found there)" for n in sorted(gone)))  # fmt: skip
            rest = [o for o in holder_of if o not in shown]
            if rest:
                counts: dict[str, int] = {}
                for o in rest:
                    counts[label_of(o)] = counts.get(label_of(o), 0) + 1
                kinds = ", ".join(f"{n} {lab}" if n > 1 else lab for lab, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
                if len(kinds) > REST_KINDS_CHARS:
                    kinds = kinds[:REST_KINDS_CHARS].rsplit(", ", 1)[0] + ", ..."
                lines.append(f"  +{len(rest)} other object{'s' if len(rest) > 1 else ''} the steps do not name ({kinds});"
                             " detect or nearby shows what is around you")  # fmt: skip
            return lines

        lines = render()
        # Too long: drop the least needed objects (they join the summary) until it fits.
        keep_first = {held_id} | (set(nav.held_contents(held_id)) if held_id else set())
        while max_chars is not None and sum(len(x) + 1 for x in lines) > max_chars and len(shown) > len(keep_first & shown):
            drop = next(o for o in reversed(ranked) if o in shown and o not in keep_first)
            shown.discard(drop)
            lines = render()
        return lines

    def _belief_tag(self, obj: str, fact, conf_of, now: float) -> str:
        """How the agent knows where `obj` is, and how sure: "(you put it here 1:00 ago)", "(probably; seen
        here 40:00 ago)", "(maybe; looked here 1x, not seen)". Nothing for a map object not yet doubted."""
        entry = self._map.get(obj)
        level = band(conf_of(obj)) if conf_of is not None and entry is not None else "sure"
        if fact is not None and fact.source == YOU:
            how = f"you put it here {_duration(now - fact.t)} ago"
        elif fact is not None and fact.source == SEEN:
            how = f"seen here {_duration(now - fact.t)} ago"
        elif fact is not None and fact.source == TOLD:
            how = f"told {_duration(now - fact.t)} ago"
        elif entry is not None and entry.note:
            how = f"remembered: {entry.note}"
        else:
            how = ""
        if entry is not None and entry.misses:
            how += ("; " if how else "") + f"looked here {entry.misses}x, not seen"
        if not how:  # a map object nobody has doubted: the map is a prior anyway (the prompt says so)
            return "" if level in ("sure", "probably") else f" ({level}; map, not checked)"
        return f" ({how})" if level == "sure" else f" ({level}; {how})"

    def _held_id(self) -> str | None:
        held = self._nav.held
        return held["id"] if held else None

    def _now_lines(self) -> list[str]:
        lines = [f"holding: {self._held_id() or 'nothing'}"]
        if self._robot.get_status().status == MotionStatus.MOVING:
            name = getattr(self._time, "motion_name", None) or "a motion"
            lines.append(f"motion: {name} in progress")
        else:
            lines.append("motion: none")
        loose = [t for t in self._bus.timers.values() if t.step_id is None]
        if loose:
            lines.append("timers: " + ", ".join(self._timer(t) for t in loose))
        fired = [e for e in self._bus.delivered if e.kind == "timer" and e.step_id is None
                 and self._clock.now() - e.time < 600]  # fmt: skip
        if fired:
            lines.append("timers gone off: " + ", ".join(
                f"'{e.data.get('timer')}' {_duration(self._clock.now() - e.time)} ago" for e in fired))  # fmt: skip
        alerts = [e for e in self._bus.delivered if e.kind == "safety" and self._clock.now() - e.time < 600]
        if alerts:
            lines.append("recent alerts: " + "; ".join(
                f"{e.message} ({_duration(self._clock.now() - e.time)} ago)" for e in alerts[-3:]))  # fmt: skip
        return lines

    def _went_off(self, step_id: str | None) -> list[str]:
        """Timers and monitor results for this step that already fired: they stay
        visible until the step is finished (the event itself is shown only once)."""
        out = []
        for event in self._bus.delivered:
            if event.step_id != step_id or event.kind not in ("timer", "monitor"):
                continue
            ago = _duration(self._clock.now() - event.time)
            if event.kind == "timer":
                out.append(f"TIMER '{event.data.get('timer')}' WENT OFF {ago} ago")
            elif event.data.get("passed"):
                out.append(f"MONITOR PASSED {ago} ago")
            else:
                out.append(f"monitor timed out {ago} ago")
        return out

    def _timer(self, timer) -> str:
        return f"timer '{timer.name}' {_duration(max(0.0, timer.due - self._clock.now()))} left"

    def _since(self, step_id: str, status: str) -> float | None:
        for edit in reversed(self._store.edits):
            if edit.step == step_id and edit.change.endswith(f"-> {status}"):
                return self._clock.now() - edit.t
        return None

    def _next_pending(self) -> str | None:
        done = {s.id for s in self._store.live.steps if s.status in (DONE, SKIPPED)}
        for step in self._store.live.steps:
            if step.status == PENDING and all(d in done for d in step.depends_on):
                return step.id
        return None


def _row(indent: str, place: str, contents: str, width: int = 30) -> str:
    """A KITCHEN line: the place, then what is on / in it in a column (or after a gap)."""
    head = indent + place
    if not contents:
        return head
    return f"{head:<{width}}  {contents}" if len(head) < width else f"{head}   {contents}"


# KITCHEN relevance: pending steps after the active ones whose objects are shown; things you put down this recently
# (run s), at most this many, are shown too; the summary's list of other kinds is cut here; the planner's KITCHEN cap.
FOCUS_PENDING = 2
RECENT_S, RECENT_N = 180.0, 6
REST_KINDS_CHARS = 120
PLANNER_KITCHEN_CHARS = 8000

# Acting on a target: what it teaches is kept (LEARNED BY DOING).
_LEARN_FROM = {"align", "pick_up", "place", "open", "close", "turn_on", "turn_off", "lower_into", "pour"}
_PROGRESS = {"pick_up", "place", "open", "close", "turn_on", "turn_off", "complete"}
_OPENABLE = {"fridge", "cabinet", "microwave", "oven", "drawer", "dishwasher"}
_CONTAINERS = {"fridge", "cabinet", "microwave", "drawer", "oven", "toaster", "pan", "pot", "bowl", "mug", "sink", "egg cracker"}
_DID = {"open": "opened", "closed": "closed", "on": "turned on", "off": "turned off"}


def _duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"
