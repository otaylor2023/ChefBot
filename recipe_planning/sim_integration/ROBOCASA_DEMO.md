# Recipe agent → RoboCasa: the demo on the Batcomputer

Branch `recipe-robocasa-integration` (from `demo-ux` 7f84ec3; not merged). Everything runs on the Batcomputer; open the
pages from any machine on the tailnet. RoboCasa is NOT installed on the Mac (by decision).

## What is where

| | Batcomputer |
|---|---|
| checkout | `/mnt/d/Jack/Documents/Stanford/Course_Work/Engineering_AI_Agents/ChefBot_rcint` |
| RoboCasa env (existing, unchanged) | `/mnt/d/Jack/miniconda3/envs/chefbot` (Python 3.11, mujoco 3.3.1, robosuite 1.5.2, robocasa 1.0.1 from `~/robotics`, assets 23 GB) |
| our UI env (new, small) | `/mnt/d/Jack/Documents/Stanford/Course_Work/Engineering_AI_Agents/recipe_agent_venv` (pydantic, pyyaml, openai) |
| model key | read from `.../Engineering_AI_Agents/ChefBot/.env` (never copied) |
| rendering | headless EGL on the Radeon RX 6800 XT: `MUJOCO_GL=egl` |
| shared spend ledger | `ChefBot_rcint/recipe_planning/runs/model_spend.jsonl` (cap $20 via `RECIPE_MODEL_BUDGET_USD`) |

The catalog (`recipe_planning/catalog/`, git-ignored) was copied from the Mac.

## Launch (both bound to the Tailscale address only: the viewer can spend money)

```sh
D=/mnt/d/Jack/Documents/Stanford/Course_Work/Engineering_AI_Agents; IP=100.116.98.10
PY=/mnt/d/Jack/miniconda3/envs/chefbot/bin/python
cd $D/ChefBot_rcint
# 1. ChefBot's run viewer (their front, /back, replays; starts cooks)
MUJOCO_GL=egl PYTHONPATH=$PWD setsid nohup $PY -m chefbot.scripts.run_live --host $IP --port 8791 --runs runs \
  --dotenv $D/ChefBot/.env --python $PY > $D/tmp/rcint/viewer.log 2>&1 < /dev/null &
# 2. our recipe agent UI
cd recipe_planning
OPENROUTER_API_KEY="$(grep '^OPENROUTER_API_KEY=' $D/ChefBot/.env | cut -d= -f2- | tr -d "\"'")" \
RECIPE_MODEL_BUDGET_USD=20 CHEFBOT_VIEWER=http://$IP:8791 \
  setsid nohup $D/recipe_agent_venv/bin/python -m recipe_agent serve --host $IP --port 8765 > $D/tmp/rcint/recipe_ui.log 2>&1 < /dev/null &
```

Pages: http://batcomputer.tail26e5f7.ts.net:8765/chat (ours) · http://batcomputer.tail26e5f7.ts.net:8791/ (their front) ·
http://batcomputer.tail26e5f7.ts.net:8791/back (operator view).

Stop: `pkill -f "recipe_agent serve --host $IP"`; `pkill -f "run_live --host $IP"` (check `curl -s http://$IP:8791/api/active` is `{}` first).

## The verified demo, from the chat page (the run view)

Start: http://batcomputer.tail26e5f7.ts.net:8765/chat

1. A fresh chat shows "RoboCasa demo": **Use the RoboCasa setup** (loads example `chefbot_robocasa` as setup revision 1).
2. The setup now shows **Verified demo recipe** (Za'atar Olive Oil Fried Eggs): as published (doesn't run) vs the adapted
   variant (8 changes, ran once and passed), the changes, and what it was tested with (`sim_integration/verified_demo.json`,
   written by `record_verified_demo.py` from the run's own start.json/end.json/job.yaml).
3. **Try verified demo recipe** (`POST /api/robocasa/demo`): the recipe comes from the local catalog (no search), its stored
   Recipe IR is reused, and prepare (revalidate against THIS conversation's setup, then map) starts in the background;
   the call returns at once. The run view opens at
   `/chat#<sid>/robocasa/<cid>`: Selected recipe → Constraint checks → Adaptations and job → Execution plan → Robot
   actions → Final-state verification, each waiting / running / completed / blocked / failed. "Same variant as the
   verified run" = today's job fingerprint equals the verified one (`de0d063d…`); otherwise it says it is not verified.
4. Tick "I reviewed these 8 changes" → **Start simulation**. Start sends the reviewed fingerprint and setup revision; the
   server refuses if either changed, if this recipe already has a run, or if the viewer is running any cook. The job is
   frozen as `chefbot/jobs/ui_<recipe>_<fp8>.yaml`; after the run, the run folder's job.yaml is fingerprinted again.
5. While it runs: LIVE robot camera (`live.jpg`, written by the recorder about once a second), current step and plan,
   every tool call with its technical details (the viewer's own trace steps), elapsed time, LLM cost / cap, **Stop**
   (click twice). After: RECORDED video, each required outcome passed/failed, final kitchen state.
6. Reload or Back/Forward reconnects to the same run (state is in `runs/agent/<sid>/robocasa_runs.json` and the viewer).
   Links: our trace (`/flow#<sid>/robocasa/robocasa_<cid>`: map → review+start (viewer id) → end (run id, verdict, cost)),
   the run ID, ChefBot's back view. **Watch previous verified run** opens the earlier replay; it never starts a run.

### Searching under the RoboCasa cook (4493447)

- Every card gets a **quick check** (`robocasa_bridge.quick_check`): the same converter the job uses, run in memory on the
  page's ingredient list and step sentences (or the Recipe IR if this conversation has one). No model call, about 20 ms.
  Status: *Ran successfully in RoboCasa* (the verified demo's URL) · *Compatible, not run yet* (no blocker, from a detailed
  extraction) · *Needs the detailed check* (no blocker from page text alone) · *Can't run in RoboCasa* (a blocker).
- The shortlist shows the runnable cards first, in that order; incompatible cards sit behind **Show N incompatible recipes**. If
  none qualify it says so and offers the verified demo variant. Nothing here changes what the converter supports: left-out
  liquids and pre-cut foods stay labelled adaptations or blockers.
- **Prepare and open the RoboCasa pipeline** (`POST /api/robocasa/prepare`) returns at once and opens the run view. A
  quick-check blocker shows immediately (status `blocked_quick`, nothing spent) with **Run the detailed check anyway**.
  Otherwise `Session.select` runs in a thread; the view polls `prepare` and shows the extraction state (reused / cached /
  new), each model call or retry with its time, error and cost, elapsed time, and **Cancel extraction** (the call in flight
  finishes and is billed; no further call starts). State: `runs/agent/<sid>/robocasa_<cid>/prepare.json`; a prepare that a
  server restart interrupted reads as "interrupted: prepare it again".
- Checked: the earlier session's noodle recipe (Honey Sesame Shirataki, 171.5 s of extraction, 37 blockers) gives the same
  37 blockers from the quick check alone.

## The journey in our UI (first version)

1. Setup: Who's cooking → `chefbot_robocasa (simulation)`; Ingredients → Advanced: load example setup → `chefbot_robocasa`
   → Load as a new revision. (Kitchen = one of each RoboCasa food with a model; no staples.)
2. Ask for a dish; cards are checked against that setup as usual.
3. Choose → Prepare cooking plan: the validated plan for the recipe AS PUBLISHED (normally "blocked" in RoboCasa).
4. RoboCasa simulation → Map to a RoboCasa job (`/api/robocasa/map`, from the selection's handoff file; no search):
   - As published: compatible or not; Adapted variant: compatible or not.
   - every ingredient line and step: exact / labelled adaptation / blocker (`recipe_ir/to_robocasa.py`).
   - a job `chefbot/jobs/ui_<recipe>.yaml` only when the adapted variant has no blocker.
5. Tick "I reviewed these N changes" → Run in RoboCasa (`/api/robocasa/run` → the viewer's `/api/start`, library chefbot,
   seed 0, LLM cap $2, video). Budget checked before; actual cost recorded after.
6. The panel follows the run, then shows the ground-truth verdict, missing checks, the final kitchen state, the cost and a
   replay link (`:8791/?replay=<run>&jump=end`).

## Verified on the Batcomputer (2026-12-07)

| check | result |
|---|---|
| scene load (layouts 1, 2) | pass, ~5 s each |
| base command / zero command | pass |
| shoulder camera render (EGL) | 640×480 in 32 ms; real image; depth correct where the arm doesn't occlude. `test_shoulder_camera_rgbd_agrees_with_ground_truth` FAILS (1 of 4 burners matched, needs 2): this robosuite/robocasa install's arm rest pose hides 3 burners |
| arm joint targets, gripper width; carry a mug to a burner; fridge open/close | 10 passed in 163 s |
| headless EGL bug in `env.py` (null display compared by identity) | fixed (eba2761) |

## Runs (2026-12-07, Batcomputer unless noted). Cooking verdict and artifacts reported separately.

| run | where / config | cooking (ground truth) | artifacts | cost |
|---|---|---|---|---|
| `2026-12-07_192454_web_frittata_symbolic_s0` | Mac, SYMBOLIC kitchen, library jack, `cook.py --job web_frittata` | SUCCESS | run files yes; trace page crashed (fixed 971e374, rebuilt) | $0.776 |
| `2026-12-07_194250_web_frittata_robocasa_s0` | RoboCasa, documented job unchanged, `cook.py` default library **jack** | FAILURE: aborted at step 1 (jack's crack needs an egg cracker; RoboCasa has none) | video, report, conversation; no trace (cook.py stopped; fixed 2b80a72) | $0.535 |
| `2026-12-07_194940_web_frittata_robocasa_s0` | RoboCasa, same job, `--library chefbot` (what the viewer's /api/start uses) | FAILURE: 7/7 plan steps done; missing `cheese: cook state = cooked` (served at 2:31 of heat; cheese is cooked at 3:00) | video 25 MB, report, conversation; trace rebuilt after the fact | $0.587 |
| `2026-12-07_200351_ui_za_atar_olive_oil_fried_eggs_robocasa_s0` | **our UI** → map → reviewed 8 changes → Run → viewer /api/start (library chefbot, seed 0) | **SUCCESS**: egg on the plate, set (2:30 of heat), burners off, fridge closed | video 27 MB, report, conversation, trace page, replay | $0.322 |

| `2026-12-07_213618_ui_za_atar_olive_oil_fried_eggs_de0d063d_robocasa_s0` | **run view**: fresh chat → RoboCasa setup (rev 1) → Try verified demo recipe → reviewed 8 changes → Start simulation (same fingerprint as the verified run) | **SUCCESS**: egg on the plate, set (2:30 of heat), burners off, fridge closed; executed exactly the reviewed variant | live frames, video, trace, replay | $0.324 |

| `2026-12-08_132907_ui_za_atar_olive_oil_fried_eggs_de0d063d_robocasa_s0` | **4493447 journey**: fresh chat → Use the RoboCasa setup → Try verified demo recipe (pipeline opened at once) → reviewed 8 changes → Start simulation | **SUCCESS**: all 3 required outcomes; 42 actions, 4:26 kitchen time, 165 s wall; executed exactly the reviewed variant | live frames, video, trace, replay | $0.312 |

Under the RoboCasa cook, "a quick egg breakfast" returned one card (Menemen): quick check 5 blockers (tomato paste has no
model, chopping onion/pepper/tomato), hidden behind "Show 1 incompatible recipe", the verified demo offered. Prepare on it
showed the blockers at once (`blocked_quick`, $0).

Blocked before execution (no job written, no Run button): Sweet Potato Breakfast with Fried Eggs (themediterraneandish):
roasted sweet potato and Urfa biber have no model; two cut steps (halve, cut a pocket).

Replay: http://batcomputer.tail26e5f7.ts.net:8791/?replay=2026-12-07_200351_ui_za_atar_olive_oil_fried_eggs_robocasa_s0&jump=end
(run folders are not in git; they are on the Batcomputer under `ChefBot_rcint/runs/`). The job the UI wrote is committed:
`chefbot/jobs/ui_za_atar_olive_oil_fried_eggs.yaml`; rerun without the UI:
`MUJOCO_GL=egl PYTHONPATH=$PWD $PY -m chefbot.scripts.cook "za atar fried eggs" --job chefbot/jobs/ui_za_atar_olive_oil_fried_eggs.yaml --env robocasa --library chefbot --video --max-cost 2`
(a run started that way, or from the viewer's own front, is NOT recorded in the shared ledger: add it by hand).

Shared spend after these: $4.04 of $20 on 2026-12-08 (31 ledger rows; it was $3.69 / 18 rows on 12-07, including a reconcile row for the Mac recipe ledger's $1.1261).

## Known gaps

- Seasoning words are a list: unknown spices (Urfa biber, Aleppo pepper) block as "no model" instead of "left out".
- The frittata failure is the planner serving when the egg is set; the job's success also asks for cooked cheese.
- `cook.py` default library is `jack`; the documented demo (front, /api/start) uses `chefbot`.
- The UI's first map click once showed an older result (5 changes instead of 8); a re-map showed the current one. Not reproduced.
