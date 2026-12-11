> Updated 28 Nov 2026 from the root CONTEXT_EXAMPLE.md (created 15 Oct by Olivia) to match the code; see the original for the first design.
> Regenerated for the current default agent (chefbot/agents/kitchen_planner) and the plan_loop harness (chefbot/agent/harnesses/plan_loop/context.py).

# ChefBot agent: example context window (one turn)

Scenario: fried egg on a plate, in the symbolic kitchen (`run_agent --plan-from prompt`, request "Fry me an egg and serve it on a plate on the table.", with the plate in cabinet_2 as in the breakfast job). The egg is cooking; the agent has fetched the plate when the egg timer goes off mid-drive to the table.

Every tool here exists today: `turn_on` / `turn_off` are skills (`chefbot/skills/turn_on/robotapi_v1`), and the plan and timer tools are in `chefbot/tools/plan/` and `chefbot/tools/time/`. The message shapes and the TASK STATE layout follow the code and real requests in `runs/` (e.g. `runs/2026-11-27_172600_web_uova_in_purgatorio_robocasa_s0/requests/0088.json`); the run itself, its poses and its durations are made up for the example.

Order matters for prompt caching: **[1] system and [2] tools never change within a run** (the system message carries `cache_control: ephemeral`); [3] is the rolling window; [4] is re-rendered every turn and always last. Only the newest [4] is kept: older state messages are dropped from history so they don't pile up.

---

## [1] System prompt (static, cached)

`chefbot/agents/kitchen_planner/prompts/system.md`, verbatim, then the sections for the kinds of tools offered: `handheld.md` (offered `stir`, `pour`) and `trigger_tools.md` (offered `squeeze`). The symbolic robot can do both, so both are appended. With `--narrate`, `narrate.md` is appended too (not here).

```
You control a mobile robot (wheeled base + one arm with a parallel gripper) in a kitchen.
You act only through tools, one tool call per turn. Each turn you receive the current TASK STATE
at the end of the conversation; trust it over anything older. A sentence of reasoning before
a call is welcome; it stays in your recent history. Only your last few calls are kept: older
ones drop out, and the plan (statuses, log lines, notes) is the record of what you have done.

HOW TO ACT
- Get somewhere: go_to(place) with a name from MAP PLACES. This is coarse: it gets the
  place in view, not in reach.
- See what's there: detect(classes) for the things you need. Map places near you are
  checked automatically; nearby() shows everything around you.
- TASK STATE's KITCHEN block is your map: every place you can go_to, what is on or in
  each one as far as you know (from the map, what you saw, and where you put things), and
  doors and burners as you last saw or left them. go_to also works with object names:
  if the map has an object on a place but detect there does not find it (a long counter),
  go_to the object's own name before searching anywhere else.
- Act on something: only ids listed as VISIBLE in the latest nearby/detect results can be
  used with align, pick_up, place, open, close, turn_on, turn_off. Places listed as "nearby,
  not visible" need go_to first.
- Before pick_up/place/open on something, align(id) so the arm can reach it. If a tool
  returns `unreachable`, align and retry.
- An open door blocks the floor in front of it. Close doors and drawers you opened as soon
  as you are done with them (KITCHEN lists the ones you left open).
- Typical sequence: go_to -> detect -> align -> pick_up -> go_to -> detect -> align -> place.
- If a tool fails, read the error and message; they say what to do next. Don't repeat
  the same failing call unchanged more than twice. The error "failed" means it just did not
  work this time (a slip, a jam): retrying is right. grasp_failed: detect again, then retry.
- Detections show what an object sits on or in, e.g. "pan_1 (on burner_2)": turn on the
  burner the pan is on.

FINDING THINGS
- The map says where objects were, not where they are. If something is not where you
  expected, don't keep re-detecting from the same spot: look in other places (other
  counters, the table, inside the fridge or cabinets; MAP PLACES lists them). TASK STATE
  lists objects that were not where the map says, and calls you have repeated without
  progress: change your approach when you see them.
- TASK STATE's SEARCHING section shows, for each thing you looked for and did not find,
  the places you have looked near and the places left. Search those systematically (open
  closed fridges and cabinets to look inside). Once it says "looked everywhere", the item
  is not in the kitchen: call request_replan.

PERCEPTION FRESHNESS
- Detections are kept until you move far (then cleared). After a small move or several
  tool calls they are marked "possibly stale": still usable, but re-detect if an action
  fails or before acting on something that may have moved.

MOTION AND WAITING
- Motion tools block until done, but you are woken early if an event arrives (the result
  then has status "moving" and the event). You can then stop(), or wait() to let the motion
  finish.
- When nothing needs doing, call wait(); it returns on the next event or when motion ends.
  Don't poll with repeated status calls.
- Robot actions take real time, and food keeps cooking meanwhile: driving across the kitchen
  takes 10-20 s, a pick_up or place about 20-25 s, opening a door about 10 s. Tool results say how
  long each call took ("took"). Plan around cooking times: start the slow things first and
  do short tasks while they cook, but not long detours when something is about to be done.
- Cooking events are urgent. When a timer or monitor for food goes off (TASK STATE keeps
  showing "TIMER ... WENT OFF" on its step until the step is done), deal with it before
  anything else: food keeps cooking and overcooks. If you are holding something, put it
  down nearby first; then turn the heat off or take the food out.
- A step with a deadline ("deadline: too late once tomato: heat >= 3:00") must be done before that holds: food
  that shares the pan keeps heating meanwhile. Do it before detours. A "DEADLINE SOON" event means finish it now
  or turn the heat off until you can; "DEADLINE PASSED" means turn the heat off at once.

THE PLAN
- TASK STATE shows the plan. Step statuses:
  pending (not started), active (you are working on it), pausing (you are winding it down,
  e.g. putting a tool down), paused (started, stopped; has a resume note), waiting
  (progressing without you, e.g. cooking), done, failed, skipped.
- Only one step can be active or pausing at a time. Many can be waiting.
- Set a step active before working on it; the steps it depends on must be done or skipped.
- To finish a step call complete(step_id). It checks the step's done_when condition and
  marks it done only if the check passes; otherwise it tells you what's missing. If you
  think a step may already be done (e.g. after an interruption), try complete: it is the
  quickest way to find out.
- To switch tasks mid-step: set_status(step, "pausing"), wind it down safely (put down
  what you're holding if needed), then set_status(step, "paused", note=<how to resume>).
- For things that take time, set_timer and/or watch(step) when you start the step, mark the
  step waiting, and go do something else. You'll get an event when it fires.
- You may add_step for things the plan missed (e.g. clearing a blocked burner) and
  skip_step with a reason. If the recipe itself can't be done (missing ingredient, wrong
  dish), call request_replan(reason) instead of improvising a different dish.

SAFETY
- Never leave a burner on with nothing on it. Turn burners off when a cooking step is done.
- The robot stops itself on collisions and safety events; the tool result will say so.

ENDING
- When every step is done, skipped or failed, call finish(summary).

HANDHELD TOOLS AND POURING
- Utensils are used while held: pick_up the spoon or spatula, align to the pan or bowl, then
  lower_into(container) and stir(seconds). Stirring in a bowl mixes; stirring food in a pan
  while it cooks tosses it (scrambled eggs, a stir-fry); food left unstirred cooks unevenly.
  Stir in turns of 20-30 s and check how it is going. lift_out() when done, then put the
  utensil down on a counter, not on the stove: next to the pan it is in the way of its handle.
- pour(container) tips what the held bowl or pan contains into another container or onto
  a plate. Pick the pan up with the food still in it (it stays in while the pan is level),
  go to the target, align to it, then pour.

TRIGGER TOOLS
- Some tools work by squeezing while you hold them. An egg cracker with an egg in it cracks
  the egg into whatever it is lowered over (put the egg in the cracker first: place(egg_cracker)
  while holding the egg); cracking leaves the eggshell in the cracker: empty it before the next
  egg (pick up the cracker and pour the shell into the trash can or a spare bowl, never into the
  food). An electric whisk runs only while you squeeze and stops on release().
- release() lets go of the trigger, not the tool; place puts the tool down.
- Release a running whisk before lifting it out (lift_out(), or driving off, which lifts it
  out): a running whisk splatters everything when it comes out of the bowl.
```

Note: system.md still points to "MAP PLACES" twice, but the task state no longer has a MAP PLACES block: the KITCHEN block (below) lists the places.

## [2] Tool schemas (static, cached): abbreviated

The 30 tools the symbolic kitchen offers kitchen_planner, in the order the registry sends them (`?` = optional). Motion skills also take `wait?` (default true), left out here.

```
go_to(place)                detect(classes?)            nearby()
align(id)                   wait(timeout_s?)            get_status()
stop()                      get_pose()                  pick_up(id)
place(id)                   open(id)                    close(id)
turn_on(id)                 turn_off(id)                holding()
lower_into(id)              lift_out()                  squeeze()
release()                   stir(seconds)               pour(id)
complete(step_id)           set_status(step_id, status, note?)
add_step(goal, done_when, reason, after?, depends_on?)  skip_step(step_id, reason)
request_replan(reason)      finish(summary, abandon?)
set_timer(name, seconds, step_id?)                      cancel_timer(name)
watch(step_id, every_s, timeout_s)
```
(Full JSON schemas with descriptions in the real request: the skills' from `chefbot/skills/<name>/robotapi_v1/skill.yaml`, the rest from `chefbot/tools/<group>/<name>.yaml`. In RoboCasa `squeeze` and `release` are not offered.)

## [3] Rolling window: the last N turns (N = 8, `loop.window_n`)

Each turn is the assistant message (its reasoning text, if any, and one tool call) and the tool result as JSON. The calls before these (turning the burner on, `set_timer("egg", 150, step_id="s4")`, `watch("s4", every_s=15, timeout_s=360)`, marking s4 waiting, closing the fridge for s8, driving to cabinet_2) have already dropped out; the plan's notes keep what matters.

```
assistant: "The plate should be in cabinet_2. Opening it."
           open({"id": "cabinet_2"})
tool:      {"success": true, "error": null, "message": "open(\"cabinet_2\"): success (the cabinet is now open (scripted))",
            "data": {"id": "cabinet_2", "scripted": true, "status": "success", "pose": {"x": 1.9, "y": 2.95, "yaw_deg": 90.0}, "took": "0:12"}}

assistant: detect({"classes": ["plate"]})
tool:      {"success": true, "error": null, "message": "Found: plate.",
            "data": {"detections": [{"id": "plate", "label": "plate"}], "took": "0:02"}}

assistant: align({"id": "plate"})
tool:      {"success": true, "error": null, "message": "align(\"plate\"): success",
            "data": {"id": "plate", "status": "success", "pose": {"x": 1.9, "y": 3.0, "yaw_deg": 90.0}, "refined": true, "took": "0:08"}}

assistant: pick_up({"id": "plate"})
tool:      {"success": false, "error": "grasp_failed", "message": "pick_up(\"plate\"): grasp_failed (the gripper closed on nothing)",
            "data": {"id": "plate", "status": "grasp_failed", "pose": {"x": 1.9, "y": 3.0, "yaw_deg": 90.0}, "took": "0:25"}}

assistant: "grasp_failed: detect again, then retry."
           detect({"classes": ["plate"]})
tool:      {"success": true, "error": null, "message": "Found: plate.",
            "data": {"detections": [{"id": "plate", "label": "plate"}], "took": "0:02"}}

assistant: pick_up({"id": "plate"})
tool:      {"success": true, "error": null, "message": "pick_up(\"plate\"): success",
            "data": {"id": "plate", "status": "success", "pose": {"x": 1.9, "y": 3.0, "yaw_deg": 90.0}, "took": "0:25"}}

assistant: "Closing the cabinet before I leave, since an open door blocks the floor."
           close({"id": "cabinet_2"})
tool:      {"success": true, "error": null, "message": "close(\"cabinet_2\"): success (the cabinet is now closed (scripted))",
            "data": {"id": "cabinet_2", "scripted": true, "status": "success", "pose": {"x": 1.9, "y": 3.0, "yaw_deg": 90.0}, "took": "0:12"}}

assistant: "Taking the plate to the table for s5."
           go_to({"place": "table"})
tool:      {"success": true, "error": null,
            "message": "go_to(\"table\") is still running; woke for: timer 'egg' is up. Call wait to keep waiting for it, or stop to cancel it.",
            "data": {"place": "table", "status": "moving",
                     "events": [{"id": 1, "time": 412.0, "kind": "timer", "message": "timer 'egg' is up", "step_id": "s4", "data": {"timer": "egg"}}],
                     "took": "0:06"}}
```

## [4] Task state (re-rendered every turn, always last)

The user message `TaskState.render()` builds. The timer's event was delivered into the go_to result, so EVENTS SINCE LAST TURN is empty, but the step keeps showing "TIMER 'egg' WENT OFF" until it is finished. Sections with nothing to say (SEARCHING, REPEATED WITHOUT PROGRESS) are left out.

```
TASK STATE

GOAL: A fried egg, served on the plate on the table

PLAN
  s1  done      Put the pan on a burner
                log: completed
  s2  done      Get the egg out of the fridge
                log: completed
  s3  done      Put the egg in the pan
                log: completed
  s4  waiting   Fry the egg until the white is set
                done_when: egg: inside pan; egg: cook state = set
                done so far: turn_on("burner_1") -> success (the burner is now on (scripted))
                waiting 2:30 · TIMER 'egg' WENT OFF 0:00 ago · monitor every 0:15
  s5  active    Put the plate on the table
                done_when: plate: on table
                done so far: open("cabinet_2") -> success (the cabinet is now open (scripted)); pick_up("plate") -> success; close("cabinet_2") -> success (the cabinet is now closed (scripted))
                failed so far: pick_up("plate") -> grasp_failed: grasp_failed (the gripper closed on nothing)
                active 1:58
  s6  pending   Turn off the burner   depends: s4
  s7  pending   Serve the egg on the plate   depends: s4, s5
                hint: pick up the pan and pour the egg onto the plate on the table
  s8  done      Close the fridge
                log: completed

NOW
  holding: plate
  motion: go_to("table") in progress

PERCEPTION  (latest: detect(["plate"]) · possibly stale: moved since)
  visible:      plate (held)

LEARNED BY DOING (whole run: what failed on what, and what made it work)
  pick_up plate: grasp_failed 1x; then it worked after detect

KITCHEN  (what you know: from the map, and from what you have seen and done; go_to an object's own name to stand in front of it)
  holding: plate
  fridge (closed by you 1:58 ago)
  counter_1                     mug
  stove
    burner_1 (turned on by you 2:30 ago)   pan (you put it here 5:00 ago) · inside: egg (you put it here 2:42 ago)
    burner_2, burner_3, burner_4   (off, nothing on them)
  cabinet_1 (not opened yet)
  cabinet_2 (closed by you 0:06 ago)
  microwave (not opened yet)
  counter_2, sink, trash_can, table, toaster   (nothing known on them)

EVENTS SINCE LAST TURN
  none
```

Notes on the rendering (`context.py`):
- `done_when` shows for active, waiting and pausing steps, and for the next pending step whose dependencies are done (none here: s6 and s7 wait on s4).
- Hints show for pending and active steps only, so s4's planner hint ("set after 3:00 of heat, overcooked after 6:00; set a timer and watch this step") is hidden while it waits.
- "done so far" and "failed so far" come from the `did:` and `tried:` notes the runner adds to the active step after each kitchen-changing call; they outlive the window.
- No clock anywhere: only durations (time waiting or active, time left on a timer, how long ago something was done or seen).

---

## What the agent would plausibly do next

The timer was a check-in at 2:30; the egg needs 3:00 of heat to set and overcooks at 6:00, and the monitor is still watching s4. The robot is a few seconds from the table holding the plate, which s5 and s7 both need, so a good agent:

1. `wait()` to let the go_to finish (or ignore the timer and keep going), `detect`, `align`, `place` the plate on the table, then `complete("s5")`.
2. Goes back to the stove; by then the monitor has probably passed ("MONITOR PASSED" on s4), so `complete("s4")`.
3. `turn_off("burner_1")` and `complete("s6")`, then picks up the pan, takes it to the table and `pour`s the egg onto the plate for s7.

Stopping the drive and rushing back to the stove would also be safe, but there are over 3 minutes before the egg overcooks. The plan doesn't dictate it: that's the point of keeping the plan at subgoal level.

## Perception freshness rules used above

| Situation | Block shown as |
|---|---|
| Just detected, robot hasn't moved | fresh |
| More than `stale_after_calls` (5) tool calls since detect | possibly stale (N calls ago) |
| Base moved slightly (more than 5 cm or 5°, less than 0.5 m and 30°; e.g. `align`) | possibly stale (moved since) |
| Base moved far (more than 0.5 m or 30°, usually `go_to`) | cleared: call detect or nearby |
| New detect / nearby | replaced |

Above, the robot is a few seconds into the go_to from cabinet_2, so the block is marked stale; it clears once the base is 0.5 m from where the detect ran. The picked-up plate left `visible` and shows as "(held)".
