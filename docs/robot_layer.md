# One robot layer: the FR3 on the real robot and in every simulator (2026-11-10)

The FR3 runs one copy of ChefBot's robot software whatever is underneath it: the real robot, the MuJoCo trainsim and
labs (agentic-skills-exploration `sim/`), and the realsim (OmniGibson). Only the hardware is swapped. The software is
`chefbot/host/` (the robot layer): the whole-body controller and its IK, the speed profile and the base's cap, the
command guard (SafetyStop: joint limits, the body's keep-out, plate clearance, the flange's floor, the floor), the
base's stops (BaseGuard), the hold on a fault, the gripper's commands, and chefbot-v1's proprio. A simulator emulates
the drivers below it (OpenSai's joint controller, the hb1 base driver, the Franka Hand's driver), with ChefBot's own
code for the first two.

## What a chefbot-v1 command went through, before (audit)

The path on the real robot: skill API (`interface/skill_api.py`) -> episode runner (`runtime/episode.py`) -> RealHost
(`environments/real/host.py`: control thread, WholeBodyController, GuardedEnv) -> RealEnv (websocket) -> onboard
server (`onboard/server.py`, watchdog) -> RedisRobot (`onboard/robot_io.py`) -> Redis -> drivers (OpenSai + the Franka
driver, the Franka gripper driver, `onboard/drivers/base/driver.py` on the Vehicle). In MuJoCo (ASE, before this
change): skill API -> the same episode runner -> SimHost (`sim/host.py`) with FR3Adapter's WholeBodyController ->
FR3Env (`sim/robots/fr3.py`) -> MuJoCo actuators.

"Now" is after this change; **bold** marks what differed.

| Layer | Real robot | MuJoCo FR3 before | Now (both) |
|---|---|---|---|
| Controller, IK | WholeBodyController, 50 ms ticks in 1/15 s steps, the embodiment's arm solver (qp), TRACKING_SLACK 0.15 rad | the same class and settings (FR3Adapter) | the same (RobotLayer.ctl) |
| Arm commands | joints only: pose targets refused (GuardedEnv) | joints only (by the controller's habit; FR3Env had no pose targets) | joints only, refused otherwise (CommandGuard) |
| **SafetyStop** (joint limits LIMITS +- MARGIN/2; keep-out of the pole and the camera on its clamp, an arm already inside may only move out; plate clearance; flange >= 0.12 m over the plate; every arm point > -0.30 m) | every arm command checked | **none**: only the controller's own steering around the body and MuJoCo's collisions | every command checked by the same CommandGuard |
| **On a fault** | the arm held at its measured joints, control thread ends, every later step "robot halted: ..." (the act's error); the base only braked on its 0.3 s command timeout | **no faults** (an IK failure holds that tick) | the layer holds the arm and tells the base to hold (hb1::stop), every later step "robot halted: ..."; in a sim the world goes on (each refused step one step of time, holding) |
| Arm joint speed | OpenSai's OTG: 0.5 rad/s, 1 rad/s^2, 5 rad/s^3 (joints 1-4; 0.6/1.5/8 for 5-7), whatever the profile asks | **the profile's rate only** (`fast`: 1.0 rad/s) | OpenSai's OTG, emulated (chefbot/host/opensai.py, Ruckig, the config's limits) |
| **Arm tracking** | joint impedance kp 300 x4, 120, 80, 30 / kv 25 x4, 12, 10, 5 N m/rad, no decoupling, gravity by the Franka (chefbot_fr3.xml) | **Menagerie position servos kp 4500/3500/2000, kv 450/350/200**, gravcomp | OpenSai's gains on the arm's actuators, the OTG's point and velocity as reference, gravcomp (FR3Env) |
| Arm limits (controller) | clipped to the config's joint limits; QP limits | the same | the same |
| Speed profile | Robot.speed: over the base cap refused | the same | the same |
| **Base speed** | hb1::max_vel_scale = min(vx/0.25, vyaw/0.8, 1) for xy and yaw together: `normal` (0.2 m/s, 0.375 rad/s) drives at 0.117 m/s | **the profile's 0.2 m/s** (FR3Env's reference at vmax[0]) | one scale, as the driver (robot_io.base_scale) |
| **Base acceleration** | the driver's Ruckig at the cap's 0.25 m/s^2, 0.8 rad/s^2; brakes at 0.25 / 0.8 | **none** (a reference moving at speed at once) | the driver's (hb1.BaseDriver: DriverLoop itself on a simulated Vehicle) |
| **Base goal lifetime** | a goal counts 0.3 s after its cmd_seq bump; then the driver brakes and holds | **forever** | 0.3 s, as the driver |
| **Base stop at each step's end** | the controller ended every step with a zero velocity: RealEnv's BASE_HOLD, hb1::stop, which brakes the base to rest before it takes another goal: with `--base` the base crawled (emulated: 15 mm in 5 s toward a goal 0.5 m away) | the zero velocity stopped the reference (almost nothing) | **fixed in the controller**: only a base driven by velocity is stopped at a step's end |
| Base velocity commands | a goal 0.5 s ahead (RealEnv) | a velocity reference | a goal 0.5 s ahead (FR3Env as RealEnv) |
| **Base stops** (BaseGuard) | with `--base-mode mocap` (run_real's default): never without live mocap; with a map, its footprint and stop model | **none** | the embodiment's base_guard in both; the sim reports mocap (EnvState.localization) where its base pose source is true or mocap, none under odometry |
| Base locked | the base holds unless the run moves it (run_real: unless `--arm`) | always free | the layer's `base` (the sims: free, as run_real by default) |
| Base pushing | the wheels' torque | the reference leads the base by <= 5 cm / 0.1 rad (BASE_LEAD) | the same lead limit on the driver's trajectory |
| Gripper commands | robot_io: width 0..0.08, speed 0.01..0.1, force 0.1..70 N; set_gripper only on a change (grasp 0.05 m/s 20 N, open = move to the driver's max width) | hand.py's own clamps (the same numbers) and on-change | the guard's clamps and on-change, then the hardware (hand.py in the sim) |
| **proprio gripper_command** | **absent** | the hand's last command (after a reset: move 0.08 m) | the last one the layer sent; at a run's start the one the hardware reports (`gripper_last_command()`: the driver's keys on the robot), so nothing is re-sent between runs (2026-11-11) |
| **proprio gripper_closure** | 1 - width / 0.08 | **1 - width / the width after the reset's settling** | 1 - width / 0.08 |
| proprio base_in_contact | False | False | False |
| **cam_to_root** | **absent** | the camera in the root frame | both (the real host: from RealEnv's camera pose and the base pose it used) |
| Hold while the skill thinks | the control thread keeps stepping toward the last row; the onboard watchdog (0.3 s) holds the robot if the laptop goes silent | the episode steps the sim holding the last row for the think time | unchanged (each side's own clock) |
| Clock | wall time; robot time counts from the skill's first request; after a fault the step count stops | simulated; the episode advances by think and model time | unchanged, but a halted sim keeps counting steps (time passes on the robot too; its step count just isn't advanced) |
| State timing | 50 Hz state over the link; a state 0.4-3 s old is waited out, older faults; arm_frozen_s > 0.5 s faults | exact, instant | unchanged (the real link is not emulated in-process; see the realsim below) |
| Camera timing | the frame is grabbed on request (15 fps cameras, ~2 MB over the link), its pose from the state when the reply arrives; the pole's mount tracked from the hand's card | rendered on the current state, pose on the same state | unchanged |
| Base pose the skill gets | the hb1 driver's wheel odometry (mocap only gates the base) | the world's base pose source (`real`: the robot folder's realism.base_pose, mocap: true + mm noise) | unchanged: **the `real` preset's mocap base pose is not what the real host gives a skill** (odometry). Left for the options (sim/options.py), not the layer |
| Start | where the robot is; `--ready` drives to READY (2.5 cm clear of the keep-out) | teleported to robot.yaml start_q | unchanged; **start_q is 0.7 cm inside the pole camera's keep-out and the twin's elbow (link 3) rests on the clamp**: the old 87 N m servos sat pressed against it 0.04 rad off |
| Ready move, confirm, dry run | real host only | - | real host only |

## The design

```
episode runner (runtime/episode.py)          one, for every host
  RealHost (real time: control thread,       SimHost (stepped: sim/host.py, ASE)
            link stalls, ready, confirm,           |
            dry run)                               |
        \                                         /
         RobotLayer (chefbot/host/layer.py)      one copy
           WholeBodyController, speed, BaseGuard,
           CommandGuard (guard.py: SafetyStop, gripper clamps),
           fault -> hold -> RobotFault, proprio, hold_row
                         |
           hardware (chefbot/host/hardware.py: an Env)
        /                                          \
  RealEnv -> onboard server -> drivers      FR3Env (ASE sim/robots/fr3.py)
                                              arm:  opensai.JointController (OTG + kp/kv)
                                              base: hb1.BaseDriver (DriverLoop on a Vehicle's Ruckig)
                                              hand: robots/fr3/hand.py (libfranka move/grasp)
```

- `chefbot/host/guard.py` CommandGuard: the real host's GuardedEnv moved, plus the gripper driver's clamps and the last
  gripper command. `environments/real/host.py` still exports GuardedEnv, SafetyStop, FLANGE_Z_MIN.
- `chefbot/host/layer.py` RobotLayer: `reset()`, `control_step(row, mode)` (a fault holds and raises RobotFault, and so
  does every step after one), `idle_step()` (a halted sim's time), `hold()`, `proprio(step)`, `hold_row()`,
  `gripper_move/grasp`, `cam_to_root`.
- `chefbot/host/opensai.py`: OpenSai's joint controller from chefbot_fr3.xml (one copy of the gains and limits).
- `chefbot/host/hb1.py`: the hb1 driver's loop (`onboard/drivers/base/driver.py` DriverLoop itself) on a simulated
  Vehicle; commands as robot_io writes them (`robot_io.base_scale` is shared).
- ASE: FR3Adapter.layer builds the RobotLayer (base free, the embodiment's base_guard) and SimHost steps it; FR3Env's
  arm, base and hand are the emulated drivers. Simulated time as before: nothing waits on the wall clock.
- The options (`ideal`, `real`) change only the simulated sensors and world (depth, calibration, base pose source,
  pads, no-slip); the layer and the drivers' emulation are the same under both.

## The hardware interface, and how a simulator plugs in

`chefbot/host/hardware.py` says what each call means (the real drivers' semantics). A simulator can provide it two ways:

| | Backend under the layer (in-process) | Driver-level emulation behind the onboard server |
|---|---|---|
| What it implements | the Env calls: get_state, set_arm_joint_targets, set_base_target, set_base_velocity, the gripper's three, wait_for_next_tick | the drivers' Redis keys (onboard/keys.py) in a FakeRedis, and camera frames to the server's `grab` (onboard/sim.py SimRobot) |
| What of ChefBot runs | RobotLayer (controller, guard, base stops, hold), the episode runner | all of that plus RealHost (its control thread and stall handling), RealEnv (50 Hz state, heartbeats, camera replies), the onboard server and its watchdog, robot_io |
| Clock | stepped: as fast as the physics, deterministic | real time only |
| Robot offline | (none) | the server going away: exactly the real robot's |
| Who uses it | the MuJoCo trainsim and labs (ASE FR3Env) | the realsim |

The emulations are shared: opensai.JointController (read the goal key, write joint positions with a little sensor
noise: the server faults a driver whose joints are frozen 0.5 s), hb1.BaseDriver (pass the FakeRedis as `store`: its
DriverLoop reads hb1::desired_pose, cmd_seq, stop and max_vel_scale as robot_io writes them and publishes the pose,
velocity and heartbeat the server reads), and the Franka Hand (robots/fr3/hand.py: the gripper keys' mode, desired
width, speed and force in; current width, grasp_success, ready, max_width out).

**The realsim should use driver-level emulation behind the onboard server.** It must run in real time anyway (so the
stepped backend's speed buys nothing), the researcher's robot connection must be indistinguishable from the real one
(the link's timing, the watchdog, camera frames arriving late with their pose read on arrival, a backend crash showing
as the robot going offline), and only this way does every line of ChefBot that runs on the robot also run against it.
The trainsim (MuJoCo) keeps the backend under the layer: stepped, faster than real time, reproducible per seed.

## Base modes: mocap or odometry (2026-11-10, the user's decision)

The base moves in one of two modes (chefbot/host/layer.py BASE_MODES; `run_real --base-mode mocap|odometry`; in the sims the
options' base mode, sim/options.py `real_mocap` / `real_odometry`), or holds (`hold`, the default on the robot).

| | `mocap` (our kitchen) | `odometry` (houses: the realsim's, real ones later) |
|---|---|---|
| Base pose the controller drives by | the hb1 driver's wheel odometry | the same |
| Stops the base when mocap is lost or stale | yes (BaseGuard; RealEnv always reports a reading, None when lost) | no: mocap is not used at all (OdometryOnly localizer) |
| A map: never into it, no faster than it can stop in the free space ahead | with `base_map` | refused (odometry drifts off any map) |
| Speed | the profile, refused over the cap (0.25 m/s, 0.8 rad/s) | also refused over `normal`'s (0.2 m/s, 0.375 rad/s asked; 0.117 m/s with the driver's one scale): interface/limits.py ODOMETRY_BASE_PROFILE |
| The driver's own stops | 0.3 s command timeout, hb1::stop's brake at 0.25 m/s^2, its ceiling | the same |
| The rest of the floor | the arm's guard (SafetyStop), the hold on a fault, the onboard watchdog (0.3 s), episode limits | the same |

What the odometry mode does not give: nothing knows where the base is in the room (odometry drifts a few mm to cm per m),
nothing keeps it off furniture or walls (no map, no contact sensing: base_in_contact is not sensed), and nothing stops it
for a lost position. A collision is stopped only by the speed (slow, braking at 0.25 m/s^2 within ~3 cm from 0.117 m/s),
the driver's timeout when commands stop, and the operator's stop. Change the cap in limits.py if a house warrants it.

The simulators take both identically: FR3Env reports mocap as EnvState.localization where its world has motion capture
(base pose source true or mocap) and a lost reading (None) where it hasn't (odometry), so `mocap` mode in a world
without mocap stops the base as the real robot does, and `odometry` mode drives there.

## What still differs (and why)

- The link: RealEnv's 50 Hz state, its stalls and camera transfer, the watchdog, are not in the in-process MuJoCo
  backend (it would need real time); the realsim gets them by plugging in behind the server.
- The arm: no Redis round-trip delay, no Franka reflexes, joint friction as Menagerie models it, OpenSai's decoupling
  quirks and the arm's sag (docs/sim-to-real.md) not modelled. Gravity is compensated exactly.
- The base: no casters (a caster flip slows the real base), no slip; BASE_LEAD caps how hard a blocked base pushes.
- After a fault a sim's step count keeps advancing (the world goes on); the real host's stops (its thread is gone).
- The sims start at start_q (inside the keep-out, above); the real robot starts where it is.
- The base pose a skill gets under `real` is mocap-like, the real host gives odometry (an option to revisit).
- The Panda's RoboCasa host (chefbot_labs robocasa_host.py, chefbot-v1) still runs the controller alone: it is not the FR3.

## Evidence episodes (2026-11-11)

While an evidence episode is open, the robot computer records both cameras (~10 Hz, RGB mp4 and 16-bit mm depth mkv)
and the robot's state (15 Hz) to its own disk (onboard/evidence.py, ops `episode_begin` / `episode_end` /
`episode_status` on the onboard server, also on its `/evidence` side channel), and RealHost writes every command the
layer accepted, its events and each control step's pose into the episode's laptop folder; the laptop fetches the
robot's files afterwards (`chefbot.onboard.evidence.fetch`). docs/evidence.md.
