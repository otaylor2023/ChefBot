# Agent evaluation: sets, conditions, results

> Updated 28 Nov 2026 from the root EVALUATION.md (6 Nov); sections up to 6 Nov unchanged, new section(s) added for
> work since: "Since 6 Nov" (development runs of the recipe pipeline, what is not evaluated yet, what the tests
> cover) and the new run folders under "Where the runs are".

Every change to the agent harness on branch `harness-memory-planner` is measured on the sets below, before and after,
in the symbolic kitchen (ground truth from the simulator; the agent never sees it). Each evaluation runs from a git
worktree frozen at the commit it measures, so later edits can't leak into it. Metrics come from each run's
`run.jsonl` (`python -m chefbot.scripts.eval_metrics`).

## Sets

| Set | Jobs | After | Measures |
|---|---|---|---|
| **Cooking** (main) | the 17 cooking jobs (`chefbot/jobs`), 2 seeds | the task set of AGENT_SPEC | success, turns, cost |
| **Requests** | the same 17 from their `prompt:`, plus 3 ambiguous (`req_*_ambiguous`, `req_sausage_where`) with a simulated user, and 1 impossible (`req_pancakes_impossible`) | HW1's persona evaluation; SayPlan's plan verification | planning from a request against the hand-written plan; asking when it should; refusing when it should |
| **Recovery** | 7 jobs with injected failures, disturbances, a blocked path, fragile eggs (`fried_egg_failures`, `_disturbed`, `_blocked`, `mixed_grill`, `scrambled_eggs_fragile`, `breakfast`, `stir_fry_served`), failure noise `on`, 3 seeds | BUMBLE (recovering from failed skills); the Orchestration Gap's recovery category | success; the same failing call repeated (inside and beyond the window); complete refused and looping |
| **Finding** | 4 stale-map jobs (`find_*`): objects moved into closed cabinets or gone before the run, 3 seeds | MessyMem's Finding family | success, finding calls, turns |
| **Memory** | 3 A-then-B sequences in one kitchen (`seq_*`): B run with A's memory and without, 3 seeds | MessyMem's long sequence without a memory reset | B's success, finding calls, turns |
| **Window** | 6 long jobs (`breakfast`, `scrambled_eggs`, `_fragile`, `mixed_grill`, `fried_egg_disturbed`, `find_two_moved`) at windows 4, 8, 16, 32, 2 seeds | the papers' compact-record vs raw-history question | success, turns, tokens |

Metric columns (`eval_metrics`): `succ` ground truth; `turns`; `cost$` LLM (executor + planner); `err` failed calls per
run; `rep<=8` / `rep>8` the same failing call made again within / beyond 8 calls; `refuse` complete refused by the
check; `loop` the longest run of failing complete calls; `find` calls before the first pick_up; `ask` planner questions.

## Steps and results

Symbolic kitchen, `claude-sonnet-5.5` (executor and planner), `claude-haiku-5.5` (judge, simulated user). Each cell:
successes / runs. Commits on branch `harness-memory-planner`; the baseline is `agents-skills-registry` (73a9c15).

### What each step changed

| Step | Commit | Change | Why (the evidence before it) |
|---|---|---|---|
| 0 | 73a9c15 | baseline: executor with hand-written plans | |
| 1 | 505efde | **planner**: a user's request to a checked plan (ask_user, cannot_do, submit_plan); replanning | runs could only start from a hand-written plan |
| 1b | 7ea2c06 | planner prompt: how cooking works in this kitchen; no invented limits; ask where to serve | step 1's 8 refusals of fried eggs ("can't crack an egg by hand") and req_sausage_where never asking |
| 1c | d78805f | planner prompt: the kitchen's cooking times and when food overcooks; no staging steps; always ask when the dish or where it ends up isn't said | step 1b's scrambled eggs (3 of 6 lost: both eggs staged on the counter, no timing) and req_egg_ambiguous not asking |
| 2-3 | 05abeb7 | step record keeps failed attempts; complete blocked after 2 refusals until the kitchen changes; SEARCHING only what was asked for | RoboCasa mixed_grill: 5 complete calls in a row against the check |
| 4-5 | 782ad2e | LEARNED BY DOING (what failed on what, what fixed it, whole run); kitchen memory across runs (`--memory`) | MessyMem: interaction-derived, persistent memory |
| 6 | 0f29f82 | finish refused once while a door the robot opened is open | every remaining finding failure was a cabinet left open |
| 1d | 84b8b3a | planner's ROBOT list keeps each skill's first sentence whole (it was cut at a colon: "align: Fine positioning:", "open: Open a fixture:") | found reading the planner's input for the demo page |

### Results

| Set | Baseline | Step 1 | Step 1b | Steps 2-3 | Steps 4-5 | Step 6 | Step 1c | Step 1d (final) |
|---|---|---|---|---|---|---|---|---|
| Cooking, hand-written plans (17 × 2) | **33/34**, $15.38 | | | | | | | |
| Requests, planned from the prompt (21 × 2) | | 29/42, $17.62 | 32/42, $19.86 | | | | 39/42, $19.30 | **41/42**, $19.83 |
| of which ambiguous, with a simulated user (3 × 2) | | 2/6 | 3/6 | | | | 6/6 | **6/6** |
| of which impossible, refused (1 × 2) | | 2/2 | 2/2 | | | | 2/2 | **2/2** |
| Ambiguous requests without a user (3 × 2) | | 0/6 | | | | | | |
| Recovery, failure noise on (7 × 3) | 20/21, 3.6 err/run | | | 20/21, 3.5 | 21/21, 3.0 | **21/21**, 3.5 | | |
| Finding, stale map (4 × 3) | 8/12, $3.06 | | | 10/12, $2.57 | 11/12, $2.50 | **12/12**, $2.43 | | |
| Memory sequences, B with A's memory (3 × 3) | | | | | 9/9, 18.3 turns, 5.8 finding calls, $0.75 | **9/9, 17.2 turns, 4.9 finding, $0.69** | | |
| Memory sequences, B without memory (3 × 3) | | | | | 7/9, 34.2 turns, 18.8 finding, $1.54 | 9/9, 31.1 turns, 13.6 finding, $1.37 | | |

Step 1d against 1c: 41/42 against 39/42. Every failure in both is a scrambled egg at the 30-minute limit or not
scrambled (1c: 3, in different jobs and seeds; 1d: scrambled_eggs seed 1, 183 turns, the fridge left open), and the
scrambled runs flip both ways between the two, so the 2 runs are within the run-to-run spread, not the fix's doing.
The other 36 runs succeed in both with about the same turns.

Requests at step 1c, the 17 cooking jobs alone: 31/34 planned from the request, against 33/34 from the hand-written
plans (baseline). The 3 failures are scrambled eggs (two at the 30-minute limit, one not scrambled): the planned
scrambles take 120 to 220 turns against about 140 for the hand-written ones.

RoboCasa (MuJoCo physics, video): hand-written plans 3/4 (fried_sausage, stir_fry, fried_sausage_poured; mixed_grill lost
to a complete loop, before step 2); fried_sausage planned from "Can you fry the sausage and put it on the plate?" (step 6
code): success, 54 turns, $0.33, the same five steps as the hand-written plan.

### Window size (steps 4-5 code; 6 long jobs × 2 seeds)

| Window (calls verbatim) | Success | Turns | Cost |
|---|---|---|---|
| 4 | 6/12 | 124 | $7.65 |
| **8** (kept) | 10/12 | 96 | $7.00 |
| 16 | 11/12 | 93 | $9.34 |
| 32 | 11/12 | 92 | $12.77 |

At 4 the agent overcooks, runs out of turns and splatters (it loses track). 8 against 16 differ by one run (a
fried_egg_disturbed at the 150-turn limit); 16 against 32 by none. Both shared find_two_moved failure was a cabinet left
open (fixed in step 6). Across the 4 RoboCasa runs, a failing call was repeated after it left the window once and
inside it 16 times: the window wasn't what failed.

### Failure analysis

- **Planner grounding (step 1):** 5 runs refused at the start and 3 aborted at a replan, all fried eggs: the planner
  believed the robot "can't crack an egg by hand" (the prompt's own words); this kitchen fries a whole egg. Fixed by
  giving the planner the kitchen's cooking rules (step 1b).
- **Not asking where to serve:** req_sausage_where served on the counter both times (step 1).
- **Doors left open:** every remaining finding failure, and the memory sequences' failures without memory (step 6).
- **Timing:** breakfast's egg overcooked (recovery baseline, window 32); mixed_grill's sausage burnt while the agent
  waited on the steak (planner run).
- **Long scrambles:** scrambled_eggs hit the turn limit once (211 turns, step 1) and 3 of 6 scrambled runs failed at
  step 1b: the planner staged both eggs on the counter before cracking (extra carrying) and gave no timing (step 1c).
- **Asking is not reliable:** req_egg_ambiguous asked both times at step 1 and never at step 1b (step 1c's rule).

### Cost

About $170 in total for every evaluation above (about 340 runs), plus $1.78 for the RoboCasa videos.

## Since 6 Nov

No set above has been run again: there is no `runs/evals/` folder after 6 Nov. What exists are development runs of
the recipe pipeline (`docs_updated/HARNESS.md`, branch full-recipe), all on uncommitted code (`start.json` records
`b3493f4-dirty`, one run `3286fc9-dirty`), one to three seeds per dish, with the code and the generated job files
changing between runs. They show what works now, not a measured before and after. Same models as above. Outcomes are
from each run's `end.json` (ground truth, `totals`, `summary`).

### Uova in purgatorio, symbolic (19 Nov)

| Job | Runs | Success | Turns | Cost per run |
|---|---|---|---|---|
| `uova_in_purgatorio` (the recipe typed as a person would, no plan) | 6 | 0/6 (1 crashed) | 62 to 94 | $0.46 to $0.86 |
| `web_uova_in_purgatorio` (from the web, as `web_job` wrote it that day) | 3 | **3/3** | 60 to 68 | $0.43 to $0.53 |

The first `uova_in_purgatorio` run had no DONE_WHEN section in the planner's input (before grounded `done_when`) and
burnt the tomato; this is the failure `chefbot/agent/plan/conditions.py` cites. The four that ended after it (planner given
DONE_WHEN and deadlines) also burnt the tomato before the egg was set, and asked for a replan.

### Web dishes through `cook.py`, symbolic (20 Nov)

Each cell is one run (one seed), in the order they were made; the job was regenerated for each attempt.

| Dish | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| pomodori in padella | **success**, 36 turns, $0.23 | | | |
| salsiccia e funghi | **success**, 67 turns, $0.47 | | | |
| patate in padella | failed: the check wanted the water on the plate | sim time limit (30 min) | **success**, 45 turns, $0.28 | |
| frittata | refused: no cracker, whisk or spoon in the job's kitchen | aborted: the egg not found, fridge open | **success**, 118 turns, $0.90 | |
| uova strapazzate | refused: no bowl or cracker | turn limit (250), $2.86 | finished, but burnt | **success**, 106 turns, $0.76 |
| uovo sbattuto | **success**, 37 turns, $0.27 | **success**, 48 turns, $0.34 | **success**, 41 turns, $0.26 | |
| uova al tegamino ("prepare for me uova al tegamino") | **success**, 60 turns, $0.42 | | | |

9 of 16 runs succeed; the last attempt at each of the 7 dishes succeeds. The first round's two kinds of failure
(cooking water in the success check, cracking without its tools) are now each covered by a `web_job` test
(`chefbot/tests/agent/test_web_job.py`: `test_cooking_water_is_not_served_and_cracking_brings_its_tools`).

### RoboCasa

- `web_uova_in_purgatorio`, planned from the web recipe: **success** on 20 Nov (`cook.py --env robocasa`, 69 turns,
  $0.57) and on 21 Nov (with video, 103 turns, $1.04).
- 27 Nov: the 21 Nov run replayed with no LLM (`chefbot/scripts/replay.py`), ground truth success, exported to Harbor. Its
  log: 1/1 planner and 103/103 executor replies used, "the runs parted at request 41".
- Not results: 8 RoboCasa runs on 20 Nov without an `end.json` (3 `web_uova_in_purgatorio`, 5 `fried_sausage`) and 2
  `fried_sausage` runs stopped at a $0.05 and a $0.12 cost limit.

### Kitchen map (Jack's)

In RoboCasa, on `tomato_egg_fridge`: 5/5 objects mapped where they are (commit `3286fc9`;
`runs/explore_sim/probe/compare.json`). On the real robot, 8 Nov: `docs/kitchen-map-next.md` (33 go_tos reached,
median 0.3 cm off; right object 14/15 and right spot 15/15 on Jack's graded tour).

### Not evaluated yet

- **The recipe pipeline as a set**: the search and its ranking, the translation, `web_job`'s mapping and the planner
  on web jobs have no fixed set, frozen code or seeds beyond the runs above.
- **Grounded `done_when` and deadlines on the sets above**: Requests, Recovery, Finding and Memory were not rerun, so
  whether planning from a request still reaches 41/42 with them is not known.
- **Libraries**: no run records a library in `start.json`, so none ran the `chefbot` library; `jack` is the default.
- **`real_kitchen` planned from a typed request**: only its dry-run test; **`tomato_egg_fridge`**: no agent run found
  in `runs/`.
- **The viewers** (`run_view`, `trace_view`, `to_harbor`, `harbor_page`): used on the runs above, tested below.

### What the tests cover (no LLM: scripted fakes)

| Tests | Cover |
|---|---|
| `chefbot/tests/agent/test_conditions.py` | grounded conditions: parsing, places, doors, burners, holding, the 2:52 tomato, recipe words left to the LLM judge, validation against the kitchen, `check_plan` refusing an ungrounded `done_when` |
| `chefbot/tests/agent/test_deadlines.py` | a deadline warns once and alarms once, finished steps not watched, the deadline's arithmetic checked with a margin, the planner told how, the plan keeping its deadlines |
| `chefbot/tests/agent/test_planner.py` | the planner with grounded `done_when` (updated to the new format) |
| `chefbot/tests/agent/test_web_job.py` | code refusing a kind the kitchen lacks, the job's kitchen, request and success check, the job loading as a scenario, water and cracking tools, a raw dish served in the bowl, a RoboCasa section only when RoboCasa has every object, the code map's boundaries |
| `chefbot/tests/test_library.py` | both libraries present, `jack` the default and its kinds the hard-coded ones, the command line over the environment, `chefbot` coherent and strict, `recipe_planning` following the same choice |
| `chefbot/tests/agent/test_run_view.py`, `chefbot/tests/agent/test_to_harbor.py` | the run view's kitchen rebuilt turn by turn, its pages, the Harbor trial with the kitchen in each step, the code map on the right step |
| `recipe_planning/tests/test_find.py` | name matching, only pages with recipe data kept and ranked, a fallback to citations, translation keeping every step |
| `chefbot/tests/agents/test_real_kitchen.py`, `chefbot/tests/environments/robocasa/test_object_map.py` | the dry run planned from a typed request; the sweep mapping every object, the fridge too |

Last full run on 28 Nov 2026 (local working tree, after the library change):

| Suite | Result |
|---|---|
| `chefbot/tests` without RoboCasa and autoresearch | 727 passed, 5 failed (3 in `robot/test_footprint.py`, 2 in `test_boundaries.py`; the same 5 failed before the library change) |
| `recipe_planning/tests` | 37 passed (also under `CHEFBOT_LIBRARY=jack` and `chefbot`) |
| `chefbot/tests/environments/robocasa/test_env.py` | 23 passed, 1 failed (`test_shoulder_camera_rgbd_agrees_with_ground_truth`), 1 skipped |
| `chefbot/tests/environments/robocasa/test_kitchen.py` | 7 passed, 1 failed (`test_food_rides_in_a_held_pan_and_pours_into_a_bowl[layout1]`) |
| `chefbot/tests/environments/robocasa/test_integration.py` | 28 passed |
| `chefbot/tests/environments/robocasa/test_manip.py` | 30 passed |
| `chefbot/tests/environments/robocasa/test_object_map.py` | crashes Python (segmentation fault) on its own, before and after the library change |

### Cost since 6 Nov

$17.57 for the 29 agent runs from 19 to 21 Nov that have an `end.json` (their `totals.cost_usd`). The recipe stages'
own calls (search, translation, extraction, mapping) record their cost in `recipe_planning/runs/find/<run>/` and are
not in that total. The 27 Nov replay made no LLM calls.

## Where the runs are

Every evaluation above is in `runs/evals/<step>__eval_<time>_<label>/` (gitignored): `results.json` and one folder per
run (`run.jsonl`, `start.json`, `end.json`, `planner.json`, `report.html`, every LLM request). To re-read one:

    python -m chefbot.scripts.eval_metrics runs/evals/baseline__eval_2026-11-06_020918_noise-task runs/evals/step6__eval_2026-11-06_021845_noise-task_finding --compare

To run a set again on the current code:

    python -m chefbot.scripts.eval_agent --tasks find_mug_moved find_egg_moved find_two_moved find_not_there --runs 3
    python -m chefbot.scripts.eval_agent --plan-from prompt --runs 2          # every job, planned from its request
    python -m chefbot.scripts.eval_sequences --runs 3                         # memory across runs

Since 6 Nov (all gitignored too):

- `runs/<date>_<job>_<env>_s<seed>/`: every agent run, now also with `view.html` (`chefbot/scripts/run_view.py`);
  `runs/index.html` lists them.
- `runs/cook/<date>_<dish>/`: each `cook.py` run, the stages' output (`1_find.txt`, `2_kitchen.txt`, `3_cook.txt`),
  and, for most, `summary.json` and `trace.html`.
- `recipe_planning/runs/find/<date>_<dish>/`: the search, candidates, the recipe, the translation, Jack's steps and
  `kitchen_map.json` (`web_job`'s mapping call).
- `runs/harbor/<run>/`: runs exported for `harbor view` (`chefbot/scripts/to_harbor.py`).
- `runs/explore_sim/probe/`: the RoboCasa kitchen map sweep.
