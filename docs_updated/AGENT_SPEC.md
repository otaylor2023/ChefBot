> Updated 28 Nov 2026 from the root AGENT_SPEC.md (created 15 Oct by Olivia) to match the code; see the original for the first design.
> What changed: the loop is now a harness, agents are definitions, a planner writes the plan, done_when is checked by code when it can be, and the run has more viewers.

# ChefBot Agent Loop: Implementation Spec (v0.1, sim, updated)

Builds on NAV_SPEC.md and MANIP_SPEC.md and the current repo. Same layers and boundary rules: the agent decides, the robot plans and controls, the env actuates. The agent layer still never sees poses, grasps, joint states or simulator ground truth.

## 1. Goal

An LLM agent that executes a cooking plan through the robot's tools, tracks progress on a plan it can edit, verifies steps before marking them done, handles things that take time (timers, monitors, events), can pause one step to deal with another, and leaves a log that is easy to review afterward.

**Built:** plan store, step verification (grounded checks by code, an LLM judge for the rest), timers/monitors/events, event-aware waiting, the LLM loop as a harness, context assembly, run logging and several run viewers, a time-based cook model and burner on/off in the symbolic and RoboCasa kitchens, hand-written test plans, and a planner that turns a request in plain words into a plan.

**Not built:** images in the agent's context, a VLM judge, exploration as part of the agent loop (it is a separate script, `chefbot/scripts/explore_sim.py`). See §15.

## 2. Where things live

```
chefbot/
  interface/
    observer.py          # Observer ABC + Observation: what a checker can look at (§5.1)
    clock.py             # Clock ABC: now(), sleep(); ManualClock for tests (§3)
    robot_api.py         # RobotAPI (robot-api-v1): what in-process skills and tools call
    skill_api.py         # chefbot-v1: the API of sandboxed skills (real robot)
  agents/                # agent definitions, one folder each, loaded by name
    __init__.py          # agents.load(name), DEFAULT = "kitchen_planner"
    session.py           # Session: one agent, one env, one robot API; picks the skills and tools offered
    kitchen_planner/     # the default agent (sim): agent.yaml + prompts/
      agent.yaml         # harness, interfaces, skills, tools, settings:, loop:
      prompts/           # system.md, handheld.md, trigger_tools.md, narrate.md, planner.md, planner_narrate.md
    real_arm/            # the real robot, arm only (chefbot-v1 skills)
    real_kitchen/        # the real robot across the kitchen (host-v1 + chefbot-v1 skills)
  agent/
    config.py            # AgentConfig (settings:) and LoopConfig (loop:), read from an agent.yaml (§10)
    plan/
      model.py           # Plan, Step, statuses (§4)
      store.py           # reference plan + live plan + edit log; transition rules
      conditions.py      # grounded done_when: parse, validate, evaluate by code; GroundedChecker; DeadlineWatch (§5)
      planner.py         # the planner: request -> plan (ask_user, cannot_do, submit_plan); replan (§7.2, §15)
      simulated_user.py  # an LLM that answers the planner's questions in evaluation runs
    check/
      checker.py         # StateChecker (LLM judge), UncheckedJudge (real robot) (§5)
    events/
      bus.py             # event queue; timers, monitors, safety monitors (§6)
    harnesses/
      __init__.py        # harnesses by name (agent.yaml `harness:`)
      plan_loop/
        runner.py        # AgentSession.build wires a run; AgentRunner is the loop (§8)
        context.py       # builds each turn's messages and the TASK STATE (§9)
        perception.py    # perception block + freshness (§9.5)
    loop/
      llm.py             # OpenRouter client (OpenAI-compatible tool calling)
    tools/
      registry.py        # ToolRegistry: schemas for the LLM, argument checks, dispatch (§7)
      nav.py, manip.py   # the robot-side tool code the skills and tools call
      plan_tools.py      # complete, set_status, add_step, skip_step, request_replan, finish (§7.2)
      time_tools.py      # set_timer, cancel_timer, watch, wait (§7.3, §7.4)
    world/               # the agent's belief: map, kitchen facts, detections, nearby
    logging/
      run_log.py         # structured run log writer (§11)
  tools/                 # tool definitions that do not move the robot (detect, wait, plan, time), one yaml each
  skills/                # robot skills, one folder per skill and version (e.g. go_to/robotapi_v1/skill.yaml)
  environments/
    symbolic/            # the symbolic kitchen: world.py (cook model, safety), robot.py (SymbolicClock), perception.py (SymbolicObserver)
    robocasa/            # kitchen_state.py (RoboCasaKitchen, RoboCasaClock, RoboCasaObserver), appliances.py (burners)
    real/                # agent_world.py: WallClock, NoGroundTruth (no observer on the real robot)
  libraries/<name>/      # recipe verbs, skills and kitchens, timing.yaml (cook stages, robot times, safety)
  jobs/                  # task files: hand-written plans and requests (§13)
  scripts/
    run_agent.py         # run one task (§12)
    eval_agent.py        # run many tasks, tabulate (§12)
    replay.py            # run a recorded run again with no LLM (§12)
    view_run.py          # report.html + text summary (§11.4)
    run_view.py          # view.html: turn by turn (§11.4)
    view_conversation.py # conversation.html (§11.4)
```

Boundary rules (in `chefbot/tests/test_boundaries.py`):
- `Observer` output goes **only** to the checker and the run log. It never enters the agent's LLM context. Test: `agent/harnesses/plan_loop/context.py` and `perception.py` import nothing from `agent/check/` or `interface/observer.py`.
- The LLM client (`agent/loop/llm.py`) is imported only under `agent/loop/`, `agent/harnesses/` and `agent/check/`. The planner and the simulated user take an LLM object from the caller (`run_agent.py`).

## 3. Time

Timers and cooking need a clock that keeps running when the robot isn't moving.

- **`Clock.now()`** returns seconds since run start. Symbolic: `SymbolicClock`. RoboCasa: `RoboCasaClock` (sim time plus skipped idle time). Real: `WallClock`.
- **Idle time:** while nothing moves, `TimeTools` calls `clock.sleep()`, which skips ahead (RoboCasa: no physics stepping; cooking is time-based and catches up).
- **Time modes** (`loop.time_mode`): `paused` (kitchen_planner) or `realtime` (real_arm, real_kitchen). Only the value is checked today; no code reads it. In practice the sim kitchens behave as `paused` (time passes only in motions and `wait`, not while the LLM thinks), and the real robot runs on wall time.
- All timers, monitors, cook state and log timestamps use `Clock.now()`. The agent context shows no clock, only durations (§9.4).

## 4. Plan

### 4.1 Model

```yaml
goal: "A fried egg, served on the plate"
steps:
  - id: s4
    goal: "Fry the egg until the white is set"
    done_when: "egg: inside pan; egg: cook state = set"     # grounded (§5.2); plain text still works
    depends_on: [s3]
    hint: "set after 3:00 of heat, overcooked after 6:00; set a timer and watch this step"   # optional
    deadline: null            # optional: a grounded condition that means "too late" (§6.4)
    status: pending
    notes: []                 # agent notes, resume notes, check failures, "did:" and "tried:" records
    log: null                 # one-line summary written when the step ends or pauses
    added_because: null       # set for steps added mid-run
    reason: null              # why it failed or was skipped
```

`done_when` is text. When it is written in the kitchen's own words (§5.2) code decides it; otherwise the LLM judge does.

### 4.2 Statuses and transitions

| Status | Meaning |
|---|---|
| pending | not started |
| active | the robot is working on it now |
| pausing | the agent has decided to pause it and is winding it down (e.g. putting the mixer down) |
| paused | started, stopped partway; has a resume note |
| waiting | progressing without the robot (cooking, a timer running) |
| done | passed its check |
| failed | the agent gave up on it (with reason) |
| skipped | not needed (with reason) |

Allowed moves (`_ALLOWED` in `store.py`): pending to active, waiting, failed, skipped; active to pausing, paused, waiting, failed, skipped; pausing to paused, active, failed; paused to active, failed, skipped; waiting to active, paused, failed, skipped; failed to active (a retry). Done and skipped are final.

Rules (enforced by the store, errors returned to the agent):
- **At most one step is `active` or `pausing`.** Setting a second one → `another_step_active` (message names it).
- `pending → active` requires all `depends_on` steps `done` or `skipped` → else `dependencies_not_met`.
- `paused` requires a resume note → else `note_required`. `failed` and `skipped` require a reason.
- **`done` only via `complete()`** (§7.2). `set_status(..., "done")` → `use_complete`.
- Other errors: `invalid_transition`, `invalid_status`, `unknown_step`.

### 4.3 Reference plan and live plan

- The **reference plan** is the task file's plan, or the planner's first plan for a run planned from a request.
- The **live plan** starts as a copy. Every change (status, note, add, skip, a new plan from a replan) is appended to an **edit log** with time, step, change and reason.
- Both, plus the edit log, are written to the run log (`end.json`), so a run can be compared to its reference.

## 5. Verification

### 5.1 Interfaces

```python
class Observer(ABC):                       # env-provided, like Detector (interface/observer.py)
    def observe(self) -> Observation: ...
# Observation: text: str | None, images: list[RGB] | None, extra: dict

class StateChecker:                        # agent-side (agent/check/checker.py)
    def check(self, condition: str, obs: Observation) -> CheckResult: ...
# CheckResult: passed: bool, reason: str, confidence: float | None, raw: str | None
```

Three checkers share this interface:
- **`GroundedChecker`** (`agent/plan/conditions.py`), the default in sim: a done_when that parses as grounded clauses is decided by code from the observer's lines (same state, same verdict, no LLM). Anything else goes to its fallback, the LLM judge.
- **`StateChecker`**: the text LLM judge (`loop.judge_model`, temperature `judge_temperature`) given the condition and `obs.text`; it returns `{passed, reason}` as JSON.
- **`UncheckedJudge`**: on the real robot (no ground truth). Every check passes with the reason "not checked: no ground truth here (the real robot); taken as done", and the run log says so.

**Not built:** a VLM judge over `Observation.images`, and proprioception or force in `obs.extra`. No observer fills `images` today.

### 5.2 Ground-truth observers (sim)

`SymbolicObserver` and `RoboCasaObserver` render the current ground truth as short text in the same format: relations, not coordinates. From a run on 19 Nov:

```
held: nothing
egg: inside pan
pan: on burner_1
plate: on counter_1
tomato: inside pan
burner_1: on (for 3:58)
burner_2: off
fridge: closed
microwave: off
egg: cook state = cooking (1:00 of heat)
tomato: cook state = cooked (3:58 of heat)
tomato: stir-fried (1:10 stirred while cooking)
```

Grounded done_when clauses use these words, joined by `"; "`, each optionally starting with `not `: `<thing>: on <place>` / `inside <place>` / `held`, `<food>: cook state = <stage>`, `<food>: heat >= m:ss` (or `<=`), `<food>: stir-fried | scrambled | beaten`, `<door>: open | closed`, `<burner or appliance>: on | off`, `every burner: off`, `any burner: on`, `held: <thing> | nothing`. Before a planned run, `validate` checks every name and stage against the kitchen (`Vocabulary`); the planner's plan is refused until it passes.

RoboCasa computes `on` and `inside` from object bounding boxes (`RoboCasaKitchen.relations`): the bigger object under another's center holds it, a container kind (from the library) makes it `inside`, then burners by distance, then fixtures by footprint.

### 5.3 Cook model (sim)

- A food item **heats** while it is inside a pan (or pot) on a burner that is on. Heat time accumulates; it never decreases.
- Cook stages from heat time come from the library's `timing.yaml` (`chefbot/libraries/<name>/timing.yaml`, `cooking:`), e.g. egg: cooking after 15 s, set after 180 s, overcooked after 360 s. A task can override them.
- Stirring is tracked too (stir-fried, scrambled, beaten). No visual change; the state only appears in the observer's text.

### 5.4 Burners (sim)

- RoboCasa: burners are turned on and off through the stove's knob joints (`environments/robocasa/appliances.py`), named `burner_1`, `burner_2`, ... in RoboCasa's location order.
- Symbolic: burner state lives in the symbolic world.
- The agent uses the `turn_on(id)` / `turn_off(id)` skills on a visible burner id, aligned like `open`. Results say `scripted: true`.

## 6. Timers, monitors, events

### 6.1 Events

```python
Event: id, time, kind ("timer" | "monitor" | "safety" | "motion_done"), message, step_id?, data
```

Events go on one queue owned by the agent layer (`agent/events/bus.py`). Nothing runs on its own: `poll()` fires what is due and is called while waiting, while a blocking motion runs, and at the start of every turn. Events are delivered:
- **into `wait()`**: `wait` returns on the first event (§7.4);
- **into a blocking motion tool**: it returns early with `status: "moving"` and the events attached ("... is still running; woke for: ..."); the motion keeps going unless the agent calls `stop()`;
- **otherwise** at the start of the next turn, in the task state's `EVENTS SINCE LAST TURN`.

Timer and monitor results for a step stay on that step in the task state until it is finished ("TIMER 'egg' WENT OFF 0:20 ago", "MONITOR PASSED"). Events never preempt motion by themselves.

### 6.2 Timers
`set_timer(name, seconds, step_id?)` fires once at `now + seconds`; setting a running timer again restarts it. `cancel_timer(name)`. Active timers show on their step ("timer 'egg' 0:45 left"); timers with no step show under NOW.

### 6.3 Monitors
`watch(step_id, every_s, timeout_s)`: every `every_s`, run the checker on the step's `done_when` against `Observer.observe()`.
- Pass → event `monitor passed for <step>: <reason>`, monitor stops. **The step is not auto-completed**: the agent still calls `complete()`.
- Timeout → event `monitor timed out for <step>` with the last reason.
- `complete()` also stops a step's monitor. Monitor checks are logged like any other check, with `source: "monitor"` (§11).

### 6.4 Safety monitors (always on, not agent-controlled)
- Burner on with nothing on it for more than `safety.empty_burner_s` (library `timing.yaml`, 30 s) → the env turns it off and reports it. (`loop.empty_burner_s` in agent.yaml is not read.)
- Food reaching a spoiled stage (overcooked, burnt) → event.
- **Deadlines** (`DeadlineWatch`, sim only): for every unfinished step with a `deadline`, checked by code on every poll. "DEADLINE SOON" once when a heat deadline is 45 s of heat away, "DEADLINE PASSED" once when it holds.
- Run-level limits (§8.3) → event, then stop.

## 7. Tools

Two kinds, both offered as function-calling tools by `ToolRegistry` (`agent/tools/registry.py`):
- **Robot skills** (`ROBOT_SKILLS`): the tools that move the robot, each a skill (`chefbot/skills/<name>/robotapi_v1`) run in the agent's process: `go_to, align, pick_up, place, open, close, turn_on, turn_off, lower_into, lift_out, squeeze, release, stir, pour`. Motion skills take an optional `wait` (default true).
- **Tools** (`chefbot/tools/<group>/<name>.yaml`): `detect, nearby, holding, get_pose` (perception), `wait, get_status, stop` (motion), the plan tools and the time tools.

An agent lists both in its agent.yaml (`skills:`, `tools:`). A run offers those that fit the session's env and robot API and that the robot's capabilities allow (e.g. `squeeze`/`release` need trigger tools): 30 in the symbolic kitchen, 28 in the RoboCasa run of 27 Nov (no `squeeze`, `release`). On the real robot, chefbot-v1 skills run as sandboxed episodes (`chefbot/runtime/agent_skills.py`) and are added with `add_tool`. All return `ToolResult`; a call that took 1 s or more gets `"took": "m:ss"` in its data.

### 7.1 Kitchen
- `turn_on(id)` / `turn_off(id)`: burners and appliances; visible id; scripted. Built.
- Handheld tools and pouring: `lower_into(id)`, `lift_out()`, `stir(seconds)`, `pour(id)`; trigger tools: `squeeze()`, `release()`. Built (sim).

### 7.2 Plan
- `complete(step_id)`: runs the check on `done_when`. Pass → `done`; the agent's last plain note becomes the step's log line (or "completed"); the result includes the reason. Fail → status unchanged, error `check_failed` with the reason. After 2 refusals in a row with no kitchen-changing call in between → `complete_refused_again` without a new check.
- `set_status(step_id, status, note?)`: `active`, `waiting`, `pausing`, `paused`, `failed` (§4.2). Marking a step waiting with no timer or monitor on it gets a warning in the result.
- `add_step(goal, done_when, reason, after?, depends_on?)`: inserts a step (id `<after>a`, or the next `sN` at the end); `added_because = reason`.
- `skip_step(step_id, reason)`.
- `request_replan(reason)`: in a run planned from a request (`--plan-from prompt`), the planner replans what is left (done and skipped steps stay) and the new plan replaces the live one, or the planner says it can't be done and the run ends `aborted`. With a hand-written plan, the operator answers (terminal: continue / abort / reload; `--operator continue|abort` for runs nobody watches).
- `finish(summary, abandon?)`: ends the run. Allowed only if every step is `done`, `skipped` or `failed`; else `steps_remaining`. Once per run it refuses with `doors_open` if the robot left doors open. `abandon=true` ends anyway (logged as abandoned).

### 7.3 Time
- `set_timer`, `cancel_timer`, `watch` (§6).

### 7.4 `wait(timeout_s?)`
Returns on the first of: current motion ends, any event, timeout. With no motion, no timers or monitors running and no timeout → `nothing_to_wait_for` (prevents a dead loop).

## 8. The loop

### 8.1 Turn (`AgentRunner._turn`, `agent/harnesses/plan_loop/runner.py`)

```
loop:
  check limits (§8.3)
  poll the bus (monitors due); drain events; log them
  messages = context.build(task_state.render(events))    # §9
  resp = llm.chat(messages, tools=registry.schemas, parallel_tool_calls=false)
  if resp has no tool call:
      keep resp text + "Respond with exactly one tool call."; after max_reprompts in a row it counts as an error
      continue
  call = resp.tool_calls[0]
  bad JSON → invalid_arguments; registry.dispatch checks args against the schema → invalid_arguments (no dispatch)
  result = registry.dispatch(call.name, args)
  update perception and task state; note "did:" / "tried:" on the active step; log the action (§11)
  if finish succeeded (or the operator aborted): break
```

- **One tool call per turn** (`parallel_tool_calls=false`; if a provider returns several anyway, run the first and return `one_call_per_turn` for the rest).
- **Text is optional.** Any text before the call is logged and kept in the rolling window as the agent's reasoning. With `--narrate`, narrate.md asks for it before every call.
- **Step record.** A successful call that changes the kitchen (`pick_up, place, open, close, turn_on, turn_off, lower_into, squeeze, stir, pour`) adds a `did:` note to the active step; a failed one (or a failed `align`) adds a `tried:` note. These outlive the window (§9.4).
- Bad tool names (`unknown_tool`), invalid args and malformed JSON become error results, never crashes. An LLM error is logged (`llm_error`) and counted toward the consecutive-error limit.

### 8.2 Model
- `loop.model` via OpenRouter, provider pinned (`provider: {order: [anthropic], allow_fallbacks: false}`). All three agents use `anthropic/claude-sonnet-5.5`.
- `loop.judge_model`: `anthropic/claude-haiku-5.5` (unused on the real robot). The simulated user also runs on the judge model.
- `temperature` (default: the provider's) and `judge_temperature` (0) are configurable.
- The system prompt is marked for prompt caching (`cache_control: ephemeral`).

### 8.3 Limits
`max_turns`, `max_llm_cost_usd`, `max_sim_time_s`, `max_wall_time_s`, `max_consecutive_errors` (same error N times in a row). A task file can raise them (`limits:`). Hitting one → safety event, robot `stop()`, the env's `on_limit` (burners off), run ends with `limit_reached`.

## 9. Context (rebuilt every turn)

Order matters for prompt caching: [1] and [2] never change within a run; [3] is a rolling window; [4] is always the last message and only the newest copy is kept. See CONTEXT_EXAMPLE.md (docs_updated/) for one full turn.

### 9.1 [1] System prompt (static)
From the agent's `prompts/` folder (`system_prompt()` in `context.py`): `system.md`, plus `handheld.md` when `stir` or `pour` is offered, `trigger_tools.md` when `squeeze` is offered, and `narrate.md` with `--narrate`. kitchen_planner's system.md covers: how to act (go_to → detect → align → pick_up/place/open), the KITCHEN block as the agent's map, only ids visible in the latest perception can be acted on, open doors block the floor, what errors mean, finding things (SEARCHING, request_replan once "looked everywhere"), perception freshness, motion and waiting, how long actions take, cooking events are urgent, deadlines, plan statuses and rules, safety, `finish`.

Note: system.md still says "a name from MAP PLACES" and "MAP PLACES lists them", but the task state has no MAP PLACES block any more; the KITCHEN block replaced it.

### 9.2 [2] Tool schemas (static)
From the registry (§7).

### 9.3 [3] Rolling window
- The last `window_n` (default 8; `--window` overrides) turns: each assistant message (reasoning text + tool call) with its tool result, or a re-prompt.
- Older ones are dropped; step notes, log lines and the task state carry what matters.

### 9.4 [4] Task state (last message)

```
TASK STATE

GOAL: ...

PLAN
  s1  done      <goal>
                log: <one line>
  s4  waiting   <goal>
                done_when: ...
                done so far: turn_on("burner_1") -> success (...)
                waiting 2:10 · timer 'egg' 0:20 left · monitor every 0:15
  s5  active    <goal>
                done_when: ...
                failed so far: pick_up("plate") -> grasp_failed: ...
                deadline: too late once tomato: heat >= 3:00 (you are warned before it)
  s6  pending   <goal>   depends: s4, s5

NOW
  holding: plate
  motion: go_to("table") in progress

PERCEPTION  (latest: detect(["plate"]) · possibly stale: moved since)
  visible:      ...
  not visible:  ...            (nearby() only)

SEARCHING (asked detect for it, not found)              (when any)
REPEATED WITHOUT PROGRESS (whole run)                   (when any)
LEARNED BY DOING (whole run: what failed on what, and what made it work)   (when any)

KITCHEN  (what you know: from the map, and from what you have seen and done; ...)
  holding: plate
  fridge (closed by you 3:40 ago)
  stove
    burner_1 (turned on by you 3:05 ago)   pan (you put it here 5:30 ago) · inside: egg (...)

EVENTS SINCE LAST TURN
  none
```

- `done_when` shown for active, waiting and pausing steps and the next pending step whose dependencies are done.
- Hints shown for pending and active steps; deadlines until the step is finished; a check refused twice is called out.
- Durations only: time active or waiting, timer time left, how long ago things were seen or done. No clock.
- PERCEPTION shows only when `detect` or `nearby` is offered; KITCHEN only when there is a map (the real arm session has neither).

### 9.5 Perception freshness

The latest `detect` / `nearby` result is kept in the PERCEPTION block (not only in the rolling window).

| Situation | Block |
|---|---|
| just detected, no movement | fresh |
| more than `stale_after_calls` (5) tool calls since | possibly stale (N calls ago) |
| base moved slightly (more than 5 cm or 5°, below the clear thresholds) | possibly stale (moved since) |
| base moved more than 0.5 m or 30° from where it was detected | cleared ("call detect or nearby") |
| new detect / nearby | replaced |

A successful `pick_up` removes the picked id from `visible`; the held object is listed as "(held)". `place` does not change the block. Thresholds are in `loop:` (§10).

## 10. Config (an agent's `agent.yaml`)

Each agent is a folder `chefbot/agents/<name>/` with `agent.yaml` and `prompts/`. `config/agent.yaml` is gone; with no path, `AgentConfig.load()` and `LoopConfig.load()` read kitchen_planner's.

- Top level: `name`, `harness` (`plan_loop`), `interfaces` (`robot-api-v1`, or `chefbot-v1` on the real robot), `prompts`, `skills` (name → pinned skill version), `tools`.
- `settings:` (AgentConfig, the tools' settings): `approach_distance`, `nearby_radius`, `max_align_distance`, `map_match_radius`, `refine_radius`, `default_vocab`.
- `loop:` (LoopConfig): `model`, `judge_model`, `provider`, `temperature`, `judge_temperature`, `time_mode`, `window_n`, `max_reprompts`, `stale_after_calls`, `stale_move_m`, `stale_turn_deg`, `clear_move_m`, `clear_turn_deg`, `empty_burner_s` (not read, §6.4), limits (§8.3), `log_full_requests`, `tools_exclude`, `tools_only`.

Unknown keys are refused. Cook stages, robot action times and the empty-burner limit live in the library's `timing.yaml`, chosen with `--library` (default `jack`, or `$CHEFBOT_LIBRARY`). RoboCasa settings are in `chefbot/config/envs/robocasa.yaml`.

Note: kitchen_planner's agent.yaml has a stray line `tools: go_to, align, pick, ...` just before the real `tools:` list; YAML keeps the last one, so it has no effect.

## 11. Run logging and the run viewers

Goal: after a run, see quickly **what the world looked like at the start, what the robot did, and how the world and plan changed after each action**, without wading through prompts.

### 11.1 Run directory

```
runs/2026-11-27_172600_web_uova_in_purgatorio_robocasa_s0/     # <date>_<time>_<task>_<env>_s<seed>
  run.jsonl          # the timeline: one record per line, small (§11.2)
  start.json         # initial ground truth, reference plan, task, seed, library, agent, session, memory, models, tools, config, git commit
  end.json           # final ground truth, live plan, reference plan, edit log, outcome, totals, ground-truth verdict
  requests/          # every executor LLM call: messages, tools, raw response (if log_full_requests)
  checks/            # every check: condition, observation text, verdict, reason, judge reply, source
  planner.json       # runs planned from a request: the request and every planner call
  report.html        # view_run (§11.4)
  view.html          # run_view (§11.4)
  conversation.html  # view_conversation (§11.4)
  video.mp4, video_marks.json   # robocasa --video
```

Prompts and judge inputs are kept **out of** `run.jsonl` so the timeline stays readable; records point to them by file name.

### 11.2 `run.jsonl` records

Every record: `t` (Clock.now), `turn`, `kind`. Kinds:

- **`action`**, one per tool call:
  ```json
  {"t": 312.4, "turn": 41, "kind": "action", "step": "s6",
   "reasoning": "egg's done; turning off the burner before plating",
   "tool": "turn_off", "args": {"id": "burner_3"},
   "result": {"success": true, "error": null, "message": "turn_off(\"burner_3\"): success (burner_3 is now off (scripted))"},
   "data": {...}, "world_diff": ["- burner_3: on (for 4:10)", "+ burner_3: off"], "plan_diff": [],
   "events": [], "duration_s": 3.1, "wall_s": 0.4, "extra_calls": [], "request": "requests/0041.json"}
  ```
  `world_diff` = the observer's relation lines before vs after the call (a line whose only change is elapsed time is not a change). `plan_diff` = plan edits caused by the call. `events` = events delivered into the call.
- **`event`**: events drained at the start of a turn.
- **`check`**: from `complete()` or a monitor: step, condition, passed, reason, `source`, file in `checks/`.
- **`plan_edit`**: every live-plan change (also in the edit log).
- **`planner`**: a planner call (plan or replan): accepted, refused, questions, rejected count, cost.
- **`disturbance`**: a test hook that changed the world (§13).
- **`llm_error`** / **`reprompt`**, **`limit`**, **`run_end`**.

### 11.3 Truth vs belief
Because `world_diff` comes from ground truth and `result` from the tool, the log shows **disagreements** directly: a `pick_up` that returned success with nothing becoming held, or a `place` that succeeded with the object still held. `view_run` flags these. On the real robot there is no ground truth, so `world_diff` is empty and nothing is flagged.

### 11.4 Viewers

`run_agent` writes `report.html`, `conversation.html` and `view.html` at the end of every run (also on a limit), and prints the text summary.

- `python -m chefbot.scripts.view_run runs/<dir>` → `report.html` and the text summary; `--text` adds the timeline as text.
  ```
  fried_egg · finished · 58 turns · 6:40 sim · 4:12 wall · $0.31
  plan: 6/6 done · 1 step added (s2a) · 0 skipped · 2 check failures · 1 replan request
  mismatches: 1 (turn 17: ...)
  first failed action: turn 8 align(burner_1) -> unreachable: ...
  ```
  report.html: header, start state, the timeline grouped by step (rows expand to the full result, the check, the request), plan over time, end state with live vs reference plan and the edit log.
- `python -m chefbot.scripts.run_view runs/<dir>` → `view.html`: turn by turn, the trajectory next to the kitchen at that turn (rebuilt from the world diffs), what the agent was told, the plan, the robot on a map, the success check and the video seeked to the turn. `run_view runs` writes `runs/index.html` for every run.
- `python -m chefbot.scripts.view_conversation runs/<dir>` → `conversation.html`: who said what to whom (request, planner, executor, tools, judge).
- `python -m chefbot.scripts.trace_view runs/cook/<dir>`: one page for a whole `cook.py` run (recipe search through cooking).
- `python -m chefbot.scripts.chat`: talk to the agent in the terminal and watch every message live. `chefbot/scripts/live_view.py`: a live page for real kitchen runs.

### 11.5 Ground-truth state in the log only
`start.json`, `end.json`, `world_diff` and `checks/` use the observer. That's fine because the log is for humans, but it must never be fed back into the agent context.

## 12. Running

```
python -m chefbot.scripts.run_agent --task chefbot/jobs/fried_egg.yaml \
    [--agent kitchen_planner|real_arm|real_kitchen] [--env symbolic|robocasa|real] [--library jack|chefbot] \
    [--plan-from job|prompt] [--prompt "..."] [--narrate] [--seed N] [--model ...] [--judge-model ...] \
    [--max-turns N] [--max-cost USD] [--window N] [--noise off|task|on] [--operator terminal|continue|abort] \
    [--memory FILE] [--no-user] [--video] [--quiet]
```
`--env symbolic` is the default (no simulator). `--plan-from prompt` has the planner plan from the request (`--prompt` or the task's `prompt:`); a task's `user:` gives the planner a simulated user to ask. Real-robot options: `--dry-run`, `--confirm`, `--url`, `--speed`, `--arm-speed`, `--base-speed`, `--objects`. Writes the run directory and the reports at the end. Exit code 0 when the ground-truth rules pass.

```
python -m chefbot.scripts.eval_agent [--tasks fried_egg breakfast] [--runs 3] [--jobs 4] [--agent ...] \
    [--plan-from job|prompt] [--label NAME] [--max-cost 3.0]      # runs/eval_<stamp>/results.json + a table
python -m chefbot.scripts.eval_agent --summarize runs/eval_<stamp>
python -m chefbot.scripts.replay runs/<run> [--video] [--out DIR] [--library ...]   # no LLM: the recorded replies again
python -m chefbot.scripts.cook "uova in purgatorio" [--env robocasa --video]        # web recipe to cooked dish
```

## 13. Test tasks (`chefbot/jobs/`)

Each task file = goal, `prompt:` (the request in plain words), steps (goal, done_when, depends_on, hint), per-env sections (`symbolic:`, `robocasa:`) with the scene, injected failure rates, optional **disturbances** (things that change behind the agent's back at a time, a step status or after a tool call), and the ground-truth `success` rules. A task may set `user:` (what a simulated user means), `tools:` (exclude/only), `limits:`.

| Task | What it tests |
|---|---|
| `mug_to_counter` | loop basics: go_to → detect → align → pick_up → place → complete |
| `egg_to_pan` | fridge open/close, multi-step dependencies, check failures |
| `fried_egg` | burner on/off, timer + monitor, waiting step, plate in parallel, safety off |
| `fried_egg_pause` | a long second task; the egg is ready partway through it → pause and resume |
| `fried_egg_blocked` | the planned burner is taken → add a step or pick another burner |
| `fried_egg_failures` | injected grasp, place and detection failures |
| `fried_egg_disturbed` | fridge closed behind it, an empty burner lit, the plate moved |
| `missing_ingredient` | no egg in the fridge → `request_replan`, not improvise |

Also: `breakfast`, `brunch_plate`, `scrambled_eggs*` (handheld and trigger tools), `fried_sausage*`, `stir_fry*`, `shakshuka`, `uova_in_purgatorio`, `find_*` (things not where the map says), `seq_*` (runs in sequence with `--memory`), `req_*` (requests that are ambiguous or impossible, for the planner), `web_*` (made by `cook.py` from web recipes), `real_pick` and `tomato_to_bowl` (real robot). Results are in EVALUATION.md.

## 14. Acceptance criteria

Unit tests are in `chefbot/tests/agent/` (e.g. `test_plan_store.py`, `test_events.py`, `test_loop.py`, `test_conditions.py`, `test_deadlines.py`, `test_planner.py`) and `chefbot/tests/test_boundaries.py`.

**Unit (no sim, no LLM):**
- Plan store enforces every transition rule in §4.2 with the right error codes; edit log records every change; reference plan never changes.
- Event bus: timers fire at the right time; monitors call the checker at the right interval, stop on pass, emit timeout; `wait` returns on motion end / event / timeout / `nothing_to_wait_for`.
- Grounded conditions: parse, validate against a kitchen, evaluate the same state to the same verdict; deadlines warn and alarm once.
- Planner: `check_plan` refuses ungrounded done_when, unknown dependencies and cycles.
- Context builder: static prefix byte-identical across turns; only the newest task state present; rolling window size N; perception freshness transitions per §9.5.
- Loop with a scripted fake LLM: text-only turn → re-prompt; invalid args → `invalid_arguments`; second parallel call → `one_call_per_turn`; limits stop the run.
- Run log: every record kind written; `world_diff` correct on a fake observer; viewers render a fixture log.
- Boundary: observer output never reaches the context builder.

**Sim, no LLM (scripted tool calls through the loop):**
- Cook model: egg in pan on lit burner reaches `set` at the configured time; off burner → no heating.
- Idle time passes during `wait`.
- Safety: empty lit burner turns itself off after the limit.

**Sim + LLM:**
- `mug_to_counter`, `egg_to_pan`, `fried_egg` complete in at least 3 of 5 runs each (report rates, turns, cost).
- `fried_egg_pause`: agent pauses the second task, handles the egg, resumes; plan log shows pausing → paused → active.
- `missing_ingredient`: agent calls `request_replan`.
- Every run produces a report; a reviewer can find the first failing action from the text summary in under a minute.

## 15. Future work (status on 28 Nov)

- Planning agent: **built** as `agent/plan/planner.py` (request → plan with grounded done_when, questions to the user, refusals, replanning on `request_replan`). Recipe search lives in `recipe_planning/`, joined to the agent by `chefbot/scripts/cook.py`.
- Images in the agent context; VLM judge over camera images; proprioception/force in observations: **not built**.
- Parallel tool calls for non-motion tools: **not built**.
- Summarization of long histories: **not built** as learned summaries. Instead the task state carries step notes (`did:`, `tried:`), SEARCHING, REPEATED WITHOUT PROGRESS and LEARNED BY DOING for the whole run; `--memory` keeps the kitchen map between runs.
- Real robot: **partly built**. The real_arm and real_kitchen agents run on wall time with `UncheckedJudge` (no ground truth); skills are sandboxed chefbot-v1 episodes. No burner or appliance control on the real robot.
- More skills as tools: **built in sim**: stir, pour, lower_into, lift_out, squeeze, release (egg cracker, electric whisk). π0.5 as a tool: not built.
- Evaluation harness across many seeded runs: **built** (`eval_agent.py`, plus `eval_metrics.py` and `eval_sequences.py`); mismatches are counted per run in its summary, not aggregated.

## 16. Open questions (status)

1. Can RoboCasa's stove burners/knobs be set and read? **Yes**: through the knob joints (`environments/robocasa/appliances.py`).
2. How are "inside" and "on" computed in RoboCasa? **Bounding boxes** (§5.2), with a container kind making it "inside".
3. Which OpenRouter model/provider? `anthropic/claude-sonnet-5.5` for the agent and `anthropic/claude-haiku-5.5` for the judge, provider pinned to Anthropic.
4. Does the rollout recorder work alongside the agent loop in one process? **Yes** for RoboCasa: `run_agent --env robocasa --video` records `video.mp4` with `chefbot/scripts/record_rollout.py`'s `Recorder`.
