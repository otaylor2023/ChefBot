# The agent harness: what changed from the agent loop on main

> Updated 28 Nov 2026 from the root HARNESS.md (6 Nov); sections up to 6 Nov unchanged, new section(s) added for work
> since: the branch full-recipe (10 to 19 Nov) and Simone's local work on it, not yet committed. Paths are under
> `chefbot/` unless they start with `recipe_planning/`, `docs/` or `runs/`.

`main` has the kitchen agent loop of AGENT_SPEC v0.1 (Olivia's): one LLM works through a plan one tool call per
turn, a judge LLM checks each step's `done_when`, a rolling window of the last 8 calls plus a TASK STATE rebuilt every
turn is its context, and it runs in the symbolic kitchen and in RoboCasa. This file says what each branch built on it
and why. Branch `agents-skills-registry` is below; `harness-memory-planner` adds its own section on top; `full-recipe`
and the local work since are last.

## The loop on main (unchanged in its behavior)

| Part | On main | Where |
|---|---|---|
| Loop | one tool call per turn; the window of the last 8 calls; TASK STATE (plan, now, perception, kitchen, events) last | `agent/loop/runner.py`, `context.py` |
| Executor prompt | how to act, find things, perception freshness, motion and waiting, the plan, safety, ending | `agent/loop/prompts/system.md` (+ `handheld.md`, `trigger_tools.md`) |
| Judge | Haiku checks `done_when` against the simulator's state, replies `{"passed", "reason"}` | `agent/check/checker.py` |
| Tools | 30 tool schemas and their handlers, written in one file | `agent/tools/registry.py` |
| Settings | the tools' settings and the loop's | `config/agent.yaml` |
| Runs | `run_agent`, `eval_agent` on `symbolic` and `robocasa` | `scripts/` |

(Paths as they were on main before the merge: `agent/loop/runner.py`, `agent/loop/prompts/` and `config/agent.yaml` are
gone, see below; `agent/loop/` keeps only `llm.py`.)

## Branch agents-skills-registry: one loop, many agents, skills from one registry, sim and real

Each step kept every agent run byte-identical (the first LLM request, the 30 tool schemas for three robots, the
scripted symbolic run) unless the step's point was to change it; commits are in `git log main..agents-skills-registry`.

### a) Evolving the loop so it runs in sim and on the real robot

- **The loop became a named harness, `plan_loop`** (`agent/harnesses/plan_loop/`: `runner.py`, `context.py`,
  `perception.py`, moved from `agent/loop/`). The loop is the same code; an agent names the harness it runs in.
- **A run is a session: one agent, one environment, one robot API** (`agents/session.py`). The session offers the
  skills the agent selects that can run in that environment and speak that API, and the tools the agent lists that work
  with it. A mismatch (an API the harness doesn't run, two skills with one name) is refused before anything is built;
  `start.json` records the session.
- **Two robot APIs.** `robot-api-v1`: a skill is a function in the agent's process (the 14 sim skills).
  `chefbot-v1`: a skill is a sandboxed program run as one episode on a host (the lab's skills and the real robot's).
  `plan_loop` runs both: on the real robot each skill call is one sandboxed episode on the real host, kept open for the
  run and continuing where the last skill left it (`runtime/agent_skills.py`); its result goes to the LLM as is.
- **The real robot** (`run_agent --env real [--dry-run] [--confirm]`, `environments/real/agent_world.py`): everything
  runs on the laptop against the onboard server, which is not changed. A robot that moves only through its skills, no
  detector, no map, the wall clock, no ground truth: a completed step is taken as done and the log says so
  (`UncheckedJudge`). Before the robot is touched, each skill's requirements are checked (a missing `GEMINI_API_KEY`
  stops the run with that message).
- **Safety for the real arm.** The arm controller refuses a planned move whose path goes into the robot's own body
  (the pole, the camera clamp) before anything is sent, by the same rule the real host's guard uses
  (`embodiments/constraints.py`); the real speed limits are enforced (`tidybot_fr3` `control.real_limits`).
  `ready/v1` moves the arm to the ready pose around the robot's body: on the robot, `pick_up/gemini_v1`'s straight move
  home grazed the pole camera's keep-out and the guard refused it.
- **A second agent, `real_arm`**: the arm only, `ready/v1` and `pick_up/gemini_v1` (Gemini Robotics ER on the wrist
  camera), the plan's tools, its own 23-line prompt, real time, 20 turns, $1. Status: the read-only check passed, the
  dry run found the pole D455 missing on USB (so: wrist camera only) and the keep-out graze (so: `ready/v1`); a live
  pick is not run yet.

### b) Designing the agent's prompts, tool descriptions and registries

- **An agent is a definition, not code** (`agents/<name>/agent.yaml`): its harness, the robot APIs it runs with, its
  prompts folder, the skills it gets (patterns: `*/robotapi_v1`), the tools it gets (by name), the tools' settings and
  the loop's (model, judge model, window, limits). `config/agent.yaml` is gone. `run_agent --agent NAME`.
- **Prompts live with the agent** (`agents/kitchen_planner/prompts/`: `system.md`, `handheld.md`, `trigger_tools.md`;
  `agents/real_arm/prompts/system.md`). `system_prompt()` adds a section for each kind of tool offered.
- **Tools that don't move the robot are a registry, one YAML file each** (`tools/<group>/<name>.yaml`: perception,
  motion, plan, time): the description the LLM reads, the arguments with their descriptions, the handler
  (`entry: owner.method`), the robot capabilities it needs, the robot APIs it works with.
- **Skills that move the robot are in the same registry as the lab's skills** (`skills/<name>/<version>/skill.yaml`):
  `interface` (robot API), `envs` (where it can run: symbolic, robocasa, mujoco_kitchen, real), `sandboxed`, `needs`
  (capabilities), `description` and `args` (what the LLM reads), `entry` (its code). A manifest that contradicts itself
  is refused when loaded. The 14 sim skills are `*/robotapi_v1`; the agent's pick is `pick_up/robotapi_v1`, beside the
  lab's `pick_up` versions.
- **What reaches the LLM**: of each tool or skill, only `description` and the arguments' descriptions, as a function
  schema. Whether it is offered at all: the agent selects it, the session's environment and API can run it, the robot
  has what it `needs`, the job doesn't exclude it.

### Unchanged from main

The executor's system prompt (moved, and `pick` renamed `pick_up` in it), the judge and its prompt, the TASK STATE,
the window of 8, the tools' code, the symbolic and RoboCasa environments.

## Branch harness-memory-planner: from a user's request to a plan, memory, evaluation, and seeing it work

Built on `agents-skills-registry`. Every change was measured before and after on evaluation sets modeled on the
robot-memory papers (MessyMem, BUMBLE, the Orchestration Gap, SayPlan, HW1's personas): `EVALUATION.md`.

### a) The loop, adapted further

- **A planner in front of the loop** (`agent/plan/planner.py`, `run_agent --plan-from prompt [--prompt "..."]`).
  On main a run could only start from a plan written in the job file. Now a second LLM turns the user's sentence into
  the plan, with three tools: `ask_user` (one question when the dish or where it ends up isn't said), `cannot_do`
  (the kitchen lacks something the dish needs), `submit_plan`. Code checks the plan (ids, dependencies, cycles, every
  `done_when` a fact about the kitchen, not a robot action) and sends problems back. `request_replan` calls it again
  with the executor's reason, keeping the steps already done. In evaluations a simulated user (Haiku, the job's
  `user:` field) answers its questions.
- **What the executor remembers beyond its 8-call window** (`plan_loop/context.py`, `agent/tools/plan_tools.py`):
  each step keeps its failed attempts (`tried:`) and how many times the check refused it; `complete` refused twice is
  blocked until a call changes the kitchen; LEARNED BY DOING keeps, for the whole run, what failed on what and what
  made it work; SEARCHING lists only what the agent asked for by name; `finish` is refused once while a door the robot
  opened is still open.
- **The kitchen remembered across runs** (`run_agent --memory PATH`): the map as the last run left it, loaded instead
  of the environment's and saved at the end.
- **The window stays 8**: 4 loses track (6/12), 8, 16 and 32 differ by at most one run (10, 11, 11 of 12) and 32 costs
  80% more; in RoboCasa a failing call was repeated after leaving the window once in 282 calls.

### b) Prompts and tool descriptions

| LLM | System prompt | Its user message | Its tools | Written |
|---|---|---|---|---|
| Planner | `agents/kitchen_planner/prompts/planner.md` (+ `planner_narrate.md`) | REQUEST, KITCHEN (what the robot knows), ROBOT (one line per skill) | ask_user, cannot_do, submit_plan | this branch |
| Executor | `system.md` + `handheld.md` / `trigger_tools.md` (+ `narrate.md`) | the last 8 calls, then the TASK STATE | the session's skills and tools (28 here) | main; unchanged here |
| Judge | `JUDGE_PROMPT` in `agent/check/checker.py` | CONDITION, STATE | none: JSON | main; unchanged |
| Simulated user | `PROMPT` in `agent/plan/simulated_user.py` | the planner's question | none | this branch |

- `planner.md` tells it how cooking works in this kitchen (a whole egg fries; scrambling needs the cracker, a bowl and
  stirring; typical times and when food overcooks), what a good plan is (steps that change the kitchen, `done_when` a
  checkable fact, the burner off, doors closed, no staging), when to ask and when to refuse. Each rule came from a
  failure in the requests evaluation: 29/42, then 32/42, then 39/42, then 41/42.
- The planner's ROBOT list is the first sentence of each skill's own description (`skills_text`): the descriptions
  in the registry are the one source for both LLMs.
- **Narration** (`run_agent --narrate`, on in the chat): `narrate.md` and `planner_narrate.md` ask both LLMs to say
  what they do and why before each call. Off in evaluations, so their prompts and results are unchanged.

### c) Seeing it work

| What | How |
|---|---|
| Talk to the agent live, as in HW1's chat | `python -m chefbot.scripts.chat [--env robocasa --video]` |
| A run as who said what to whom | `runs/<run>/conversation.html` (every run; `view_conversation`) |
| The request, questions, answers and plan in the report | `runs/<run>/report.html`, "User request" |
| A video with the conversation beside it | `python -m chefbot.scripts.chat_video runs/<run>` → `chat_video.mp4` |
| Everything the LLMs saw and returned | `runs/<run>/requests/*.json`, `planner.json` (raw outputs, the whole exchange), `checks/` |

### Results (symbolic kitchen; RoboCasa for the videos)

Requests planned from the user's sentence 41/42 (hand-written plans 33/34); ambiguous requests 6/6 with a user to ask,
0/6 without; the impossible request refused 2/2; recovery with injected failures 21/21; finding moved objects 12/12
(8/12 before); with the kitchen remembered, the second task in a sequence takes 17 turns instead of 31. RoboCasa:
fried sausage from the typed request, success, 50 turns, $0.34 (`runs/2026-11-06_102238_fried_sausage_robocasa_s0`).

## Branch full-recipe, and the local work on it: from a dish's name to a cooked dish

`full-recipe` starts from Jack's `kitchen-map` (itself on main `c5fac1a`), takes `harness-memory-planner` (merge
`3c749c3`, 10 Nov) and Jack's `recipe-harness` (merge `b3493f4`, 19 Nov). Commits: `git log --since=2026-11-07`. The
local work (part b) is not committed; its runs record `b3493f4-dirty`. The reasons below are the commit messages' and
the code's docstrings'.

### a) On the branch (commits, 10 to 19 Nov)

- **The merge of harness-memory-planner** (`3c749c3`): the planner, memory beyond the window, the evaluation sets,
  the chat and its viewers, on top of the kitchen object map. Conflicts kept both sides: TASK STATE shows LEARNED BY
  DOING and keeps main's rule that KITCHEN appears only with something on the map and that the offered tools decide
  PERCEPTION; `run_agent` keeps main's `--arm-speed` / `--base-speed` and Jack's `--objects` beside `--plan-from`,
  `--prompt`, `--narrate`, `--memory`, `--no-user`, `--window`.
- **The real robot planned from a typed request** (`0fec07c`): `agents/real_kitchen/prompts/planner.md` says what
  this robot can and cannot do, to explore first when KITCHEN lacks what the request needs, to refuse fridge, stove and
  cooking requests, and to write `done_when` as a skill's result says it (+ `narrate.md`, `planner_narrate.md`). The
  chat runs on the robot (`scripts/chat.py --env real`, with `--objects`, `--dry-run`, `--confirm`, `--speed`, a red
  WORLD banner) with the unchecked judge: the simulator's would have refused every `complete` with no observation.
  Test: `tests/agents/test_real_kitchen.py` (a dry run planned from a typed request; nothing sent).
- **RoboCasa drives again** (`31c78cd`): broken on main since the base-navigation merge (31 RoboCasa tests failed).
  The simulated base spawns a few cm into a counter's cells, and the new start check refused every drive ("base is in
  collision on the map"). `escape_collision_m` (`robot/config.py`; 0.3 in `config/robot.yaml`, 0 on the real robot,
  which still refuses) first leaves straight to the nearest clear pose, then plans; `align` offers only stances the
  drive accepts (`robot/robot.py`). 31 failing tests to 0.
- **A job with an ingredient in the fridge and no hand-written plan** (`fad9637`, `jobs/tomato_egg_fridge.yaml`):
  only the planner plans it. The egg starts on a counter because nothing could be picked off the fridge's second
  shelf spot.
- **Jack's kitchen object map in RoboCasa** (`3286fc9`): `environments/robocasa/object_map.py` feeds the real
  robot's map (`perception/kitchen_map.py`) from the simulator's shoulder camera, the fridge's shelves included;
  detections are the simulator's segmentation (an upper bound on the detector, not on the mapping).
  `scripts/explore_sim.py` sweeps the kitchen and writes `kitchen.yaml`, the map an agent run loads with `--memory`.
- **Jack's recipe harness** (`b3493f4`, `recipe_planning/`): a web recipe to extracted steps to a ChefBot job, with
  its own benchmark. Described in `recipe_planning/README.md` and `recipe_planning/FINDINGS.md`; ChefBot uses it as
  the first stage of the pipeline below.

### b) Local work since (not committed)

- **Grounded `done_when`** (`agent/plan/conditions.py`). Why, from its docstring: a recipe says "until the tomato is
  soft", the kitchen reports only `tomato: cook state = cooked (2:52 of heat)`, so the judge could never confirm it
  (19 Nov: "soft" refused 9 times while the burner stayed on, and the tomato burnt). A grounded condition is written
  in the observer's own lines (`egg: inside pan; egg: cook state = set`, `tomato: heat >= 2:00`, `every burner:
  off`). The planner gets a DONE_WHEN section listing the format and each food's cook stages and times
  (`agent/plan/planner.py`); `check_plan` refuses a condition that names an object or state this kitchen lacks;
  during the run `GroundedChecker` decides a parseable condition by code (the same state, the same verdict) and hands
  anything else to the LLM judge as before (`scripts/run_agent.py`, `scripts/chat.py`). Not on the real robot.
  `planner.md` and its example now use this format.
- **Deadlines** (`agent/plan/model.py` `Step.deadline`, `conditions.py`). A step that adds a second food to a pan
  where another is cooking gets a deadline such as `tomato: heat >= 2:30`. Code checks the planner's arithmetic with
  a margin (`deadline_problems`; 19 Nov: the egg went in at 2:58 of a 3:00 deadline and the tomato burnt at 6:00).
  `DeadlineWatch`, a safety monitor on the event bus, sends DEADLINE SOON once and DEADLINE PASSED once; TASK STATE
  shows each open step's deadline (`plan_loop/context.py`) and the executor's `system.md` says what to do. The
  planner prompt adds: fetch and prepare everything before the heat goes on, and leave out soak, rest, marinate and
  chill steps (only heat changes food here).
- **Libraries** (`library.py`, `libraries/jack/`, `libraries/chefbot/`): one coherent choice of recipe verbs and
  the states they set, robot skills per kitchen, and each kitchen's kinds, what holds what, and timings. The symbolic
  kitchen (`environments/symbolic/world.py`) and RoboCasa's state (`environments/robocasa/kitchen_state.py`) read
  their kinds from it, and the timing table moved from `environments/symbolic/timing.yaml` to
  `libraries/<name>/timing.yaml`. `jack` is the default and is what ran before (it reads Jack's own verbs and skills
  profile in `recipe_planning/`); `chefbot` is ours to change, with its own copy and `strict: true` (a verb the robot
  can do must leave a state the kitchen shows). Chosen by `--library` or `CHEFBOT_LIBRARY`, passed on to
  `recipe_planning` (`recipe_planning/recipe_ir/library.py`) and recorded in `start.json`. `python -m
  chefbot.library check` reports coherence.
- **From a dish's name to a job** (`recipe_planning/find_recipe.py`, `recipe_planning/recipe_ir/find.py`,
  `scripts/web_job.py`): an LLM with web search proposes recipe pages, and a page is kept only if it carries
  schema.org Recipe data, so the recipe text always comes from the page, never from the LLM; it is translated to
  English and Jack's pipeline extracts its steps. `web_job` maps each ingredient and tool to a kind this kitchen has
  or leaves it out (one LLM call, every answer checked by code) and writes `jobs/web_<dish>.yaml`: the objects, a
  `prompt` (the recipe, Jack's steps, what was swapped or left out) and a success check, with no steps, so our
  planner plans it with grounded `done_when`. Eight such jobs are in `jobs/` (`web_*.yaml`).
- **One command** (`scripts/cook.py "uova in purgatorio" [--env robocasa --video]`): the three stages (find_recipe,
  web_job, `run_agent --plan-from prompt`), each also runnable by hand; a failing stage stops the run and says which.
- **Seeing it work**: `scripts/run_view.py` (each run's `view.html`, the trajectory turn by turn beside the kitchen
  rebuilt at that turn, the plan, the success check and the video seeked to the turn via `video_marks.json` from
  `scripts/record_rollout.py`; `run_agent` builds it at the end; `runs/index.html` lists every run);
  `scripts/trace_view.py` (one `trace.html` per cook run: every LLM call, the code checks between them, the plan,
  each turn); `scripts/to_harbor.py` and `scripts/harbor_page.py` (a run as a Harbor job, so `harbor view` can browse
  it, the kitchen state in each step's `extra`); `scripts/replay.py` (a recorded run again with no LLM, its replies in
  order, saying where the two runs part); `scripts/codemap.py` (which repo code each step ran).
- **RoboCasa on macOS** (`environments/robocasa/env.py`): MuJoCo's headless CGL context instead of GLFW, which since
  macOS 26 traps off the main thread where the cameras render; the GL context is freed on the render thread.

### Unchanged in this section

The loop's code (`plan_loop/runner.py`), the window of 8, the judge and its prompt (now behind `GroundedChecker`
for parseable conditions), the skills' and tools' code, the hand-written jobs.
