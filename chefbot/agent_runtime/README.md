# The FR3 agent runtime

Runs **agents** on the FR3: trees of programs (skills, monitors, agents calling agents) on one robot, through
ChefBot's robot layer, the same way on every host: the MuJoCo trainsim and the real robot behind its onboard
server. It is starter code: copy this folder, own the copy, change anything. It runs from the copy
(relative imports only).

## Entry point

    python -m <package> run --agent agents/open_fridge --host sim:worlds/s3 [--seed 0] [--sim real_odometry] [--video]
    python -m <package> run --bundle . --task open_fridge --host real:ws://ROBOT:PORT [--base odometry] [--ready]
    python -m <package> check --agent agents/open_fridge        # manifests and calls resolve, the call tree
    python -m <package> log OUT/robot_log.jsonl                 # the robot-side log, summarized

`<package>` is this folder's name where it is (`chefbot.agent_runtime` in ChefBot; `agent_runtime` in a bundle, run
from the bundle's folder). `--host`: `sim:WORLD_DIR` (a world folder, world.xml + annotations.yaml; needs
agentic-skills-exploration's `sim/` on the PYTHONPATH) or `real[:URL]` (RealHost: the robot layer over the onboard
server, real time, no confirmations; the robot needs nothing from the simulator). `--task NAME` takes the program
and its args from `bundle.yaml` `tasks:`; `--args JSON` merges over them. Other flags: `--wall-s`, `--model-usd`
(Gemini, with GEMINI_API_KEY here, or a lab's proxy in AGENT_MODEL_PROXY), `--vision-url`, `--astra`, `--speed`,
`--robot-dir` (a simulated body of your own), `--out`.

From Python: `run_agent(host, task, ref, out, root=..., args=..., limits=..., ledger=..., vision=...)` with any FR3
host (`hosts.make(spec, ...)`, or one you built).

## Programs

A **skill** is a folder with `main.py` (`run(robot, **args)`) and optionally `skill.yaml`. It speaks **chefbot-v1**
(ChefBot's `chefbot/interface/skill_api.py`, unchanged: registered skills such as `fr3_fridge1_v163` run as callees
as they are). `kind: monitor` makes it a **monitor** (agent-v1: observes, never moves, `robot.emit`s events).
`interface: tick-v1` makes it a stepping skill a tick-v1 agent loads (`robot.skill(name)`).

An **agent** is a folder with `agent.yaml` and `main.py`, speaking **agent-v1** (`interface/agent_api.py`: chefbot-v1
plus call / call_start / call_poll / call_wait / call_cancel, monitor / monitor_stop, events, emit, ask / answer,
link, observe with a size) or **tick-v1** (`interface/tick_v1.py`: agent-v1 ticked at 15 Hz in your process: action
handles for the base, the arm (root or odom frame, or joints) and the hand (move, grasp), guards, scopes, a behavior
tree, a blackboard, async Gemini, a supervisor). `programs.py` documents agent.yaml (`calls`, `callable_by`,
`budget`, `models`, `cameras`, `arm_only`). References are folders relative to the root (the bundle), or `./`, `../`
relative to the caller.

## Rules the runtime keeps

- **One program holds the robot at a time**: the root, then a callee until it returns or is cancelled (then its caller
  again). Anyone else's commands are refused; monitors never act. A callee that returns leaves the robot holding its
  last command; one cancelled or out of time leaves it held where it is now. Cancelling a call cancels what it called.
- **The world never pauses**: a world thread keeps the robot at 15 Hz (a simulator stepped against the wall clock,
  running behind it when it can't keep up, never skipping a step; a real host followed in real time). Requests are let
  in between steps.
- **Budgets nest**: the episode's (wall_s, model_usd, astra_calls), each program's manifest `budget` inside its
  caller's. Past its time a program is stopped and its caller told.
- **The safety floor is the robot layer's** (ChefBot chefbot/host): speed caps, joint limits, the body's keep-out,
  SafetyStop, the hold on a fault. A refused command halts the robot for the rest of the run: acts fail ("robot
  halted: ..."), the root and the holder get `robot_halted`.
- **Robot offline**: when the robot drops off (no state from the onboard server, the arm's driver silent: a restart
  of the robot's software looks the same), it holds by itself, commands fail ("robot offline: ..."), the root and the holder get
  `robot_offline`; when it answers again, control resumes where it is (odom unchanged) and they get `robot_online`.
  The episode goes on; the root decides.

Not built here (yours to add if you want them): world-collision checks, approval gates, memory, localization.

## Files

    episode.py   run_agent, AgentEpisode (processes, the holder, events, budgets, the link)
    world.py     World (the world thread, act, hold_here, rgbd, render on the main thread, video snapshots)
    actions.py   tick-v1's action handles, composed into chefbot-v1 rows (how, in its docstring)
    programs.py  manifests, references, who may call whom
    hosts.py     hosts from a spec; the link (link_lost, link_back, resume)
    models.py    Gemini directly or through a proxy
    runlog.py    the robot-side run log: robot_log.jsonl (a starter tool)
    interface/   agent_api.py, tick_v1.py (and skill_api.py if you put one here: else ChefBot's chefbot-v1)

An episode's folder: result.json, programs.jsonl, calls.jsonl, log_NN_<ref>.txt (each program's prints),
images/, robot_log.jsonl, trace.jsonl (a simulator's measurements: ground truth of your own trainsim; none on a
robot), video.mp4 with --video.
