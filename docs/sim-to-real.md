# Sim to real: what the sims should model and don't yet

What the real FR3 showed that its simulations (the digital twin, agentic-skills-exploration's `robots/fr3` since
2026-11-09, and the kitchens it runs in, its `chefbot_labs/environments`) don't reproduce. Each cost a real run. Skills trained in a sim
that lacks them carry the gap to the robot; model them in the sim's cameras and hand, with these numbers, before the
next labs.

## Depth cameras (TO MODEL: the sims render exact depth)

Measured 2026-11-06 (`onboard/calibration/depth_check.py`: a card's depth against its pose from its corners in the colour
image; frames as the skills get them, 640 x 480, depth aligned to colour):

| Camera | Distance | Depth reads | Off by |
|---|---|---|---|
| wrist D405 | 0.25 m | 1.001 x | +0.3 mm |
| wrist D405 | 0.68 m | 1.014 x | +9.7 mm |
| pole D455 | 0.35 m | 0.985 x | -5.3 mm |
| pole D455 | 0.69 m | 0.977 x | -16 mm |

- **Scale with distance**: the D405 reads long beyond its range (best 7-50 cm), the D455 short. Model it per camera as
  a scale growing with distance (a stereo camera's error grows with the square of the distance).
- **Small objects flattened at range**: the D405's 18 mm stereo baseline smooths small objects into what's behind them
  beyond ~0.5 m. An egg lying on the counter, 0.70 m away, read 1.5-2.2 cm tall (it is ~4.3), however much its mask was
  shrunk. The skill now looks again from 0.30 m (`kitchen_use/run1_v155_fr3` hold.py CLOSE_VIEW_M). Model: blur the
  depth over a window that grows with distance, or render it from a stereo pair at the real baseline.
- **Edges mix with the background**: a thin object's top edge (a standing chapstick, 1.5 cm wide) reads the counter
  behind it, dropping its top 1-1.5 cm even from 0.30 m. `hand_eye_check` takes heights from the silhouette instead.
  Model: at depth discontinuities, give pixels the far side's depth (or a mix) over a pixel or two.
- **Holes**: no depth on dark, shiny or thin parts (the pole camera found 0 depth points on a chapstick's mask once).

## The hand (modeled since 2026-11-09: agentic-skills-exploration `robots/fr3`, geometry `real`)

- **The printed fingers' length**: on the real hand their ends are 0.148 m from the flange by touch
  (`onboard/calibration/tcp.py`, robot.yaml body hand_m; the pads' middle ~0.130 m), on the 27.25 mm camera holder the
  twin doesn't have. The twin's `PRINTED_PAD_CENTER_M` 0.091 is the design's figure without the holder; the real pads
  sit ~1.2 cm further out than the design plus the holder (0.118) would say.
- **Mass**: the twin gives each printed finger the stock finger's 15 g; they are ~40 g (the end-effector load is
  0.86 kg in Desk with them, 0.75 before).
- The twin's `real` geometry (agentic-skills-exploration `python -m robots.fr3.build`, from this repo's robot.yaml,
  config and calibration) has the holder (solid, 27.25 mm), the printed fingers with their ends at hand_m and 40 g each,
  the arm's plate at body.plate_height_m (0.44 m) and both cameras at their calibrated poses; `legacy` is the twin as it
  was here up to 07ca733.
- **A move doesn't squeeze (modelled 2026-11-10: agentic-skills-exploration robots/fr3/hand.py MOVE_HOLD_N, 3 N, unmeasured; skill_api.py's docstring fixed)**: on the real Franka Hand `gripper_move` is position control: stalled on an
  object it holds that width with little force (2026-11-10: v163 closed on the fridge handle at 37.8 mm by move and the
  handle slid out at once). Only `gripper_grasp(force)` squeezes. The sims' hand (agentic-skills-exploration
  robots/fr3/hand.py) and chefbot-v1's docstring say a stalled move pushes up to 70 N: wrong, and lab skills learn it.
- **The fridge handle slips out of the printed fingers even at 70 N** (2026-11-10, the lab kitchen's stainless
  French-door fridge, fr3_fridge1_v163_grasp: grasp at up to 70 N, the handle still slides out of the pads during the
  pull). The pads' friction on smooth stainless (and/or the pull's direction against the grip) is lower than the sim's
  TPU (friction 0.95) gives. Opening this fridge needs a different grip (fingers hooked behind the bar, a pull along
  the pads' normal) or other pads, not more force.

## The arm and the cameras' poses

- The wrist camera's calibration from views behind the arm (the base card by the pole) was 2-2.5 cm off where the skills
  look; the joint calibration (`onboard/calibration/joint.py`, both cameras on one card on the counter) agrees within
  ~1 cm. A sim with exact camera poses never shows this: perturb them by ~1-2 cm and ~2 deg per episode.
- The FR3 sags a little when floating (joint 2's torque sensor is ~1.4 N m off), and the joint controller settles a few
  tenths of a degree short; neither is in the twin.

## The drivers' emulation (audit 2026-11-13; the robot was off, so OpenSai items are from a local OpenSai copy: suspected)

The sims run the robot layer unchanged and emulate the drivers (chefbot/host/opensai.py, hb1.py; agentic-skills-exploration
sim/robots/fr3.py). Where the emulation and the real drivers differ, most consequential first:

1. **Time stops in sim between skill calls**; on the robot the control thread keeps stepping toward the latest target
   while the skill thinks (environments/real/host.py's loop): after a model call the real arm has arrived, the sim's
   hasn't, and sim_time_s means different things. Fix: charge the skill's think time as idle steps in sim.
2. **No torque limits or reflexes on the sim arm** (no actuator forcerange): the real FR3 caps joint torque and its
   collision reflex stops it (the driver then stops publishing). Skills can learn to force through contact in sim.
3. **Camera frames and their poses**: on the robot a frame is posed with the state when its reply arrives (the wrist
   camera off by however far the arm moved), opening a camera takes ~1 s, and a frame on the link delays the state
   (control holds past 0.4 s, the base brakes past 0.3 s). In sim: instant, exact, no effect on control.
   Fixed robot-side 2026-11-13 (not yet run on the robot): each frame carries the state at its capture and is posed
   by it, a run holds every camera open from its start, and frames come on their own channel (/frames).
4. **The base's localization**: real odometry drifts and mocap is separate (latency, dropouts, age); the sim's are one
   pose, never stale; no caster lag or wheel slip.
5. **OpenSai's inertial feed-forward** (M(q) times the OTG's acceleration) is missing from the sim's joint controller,
   and a Ruckig failure raises in sim but only warns on the robot (suspected: check against the robot's OpenSai).
6. **Settling and sag**: the sim's joint friction already settles it 0.2-0.5 deg short (never compared with the robot);
   joint 2's torque-sensor offset and a load-mass error are unmodelled.
7. **The link**: the onboard server's 0.3 s watchdog and 50 Hz state aren't in the in-process sims; onboard/sim.py's
   stand-in base doesn't use hb1.BaseDriver (0.5 s timeout, 0.5 m/s, no acceleration limit).
8. **Refused commands**: on the robot a server refusal was only logged (RealEnv); in sim nothing is refused. Since
   2026-11-13 a refused motion command raises CommandRefused at RealEnv's next tick, a fault of the robot layer.
9. **Contact the robot can't sense**: the sim's state fills arm_in_contact / base_in_contact from MuJoCo contacts; the
   robot always reports False.
10. Smaller: the sim's arm state is exact and instant (real: up to 20 ms old, noisy qd); D455 depth in 1 mm steps; the
    pole camera's mount re-tracked during a real run, fixed in sim.

Fixed 2026-11-13 on the sim side (items 2, 4, 5, 7, 8, 9): the sim arm's torques go through the Franka driver's
joint-limit braking, configuration-dependent velocity limits and 0.98 x saturation (chefbot/host/franka.py, from
FrankaPanda redis_driver/main.cpp; its 100 N m / 100 N collision thresholds never trip, so no external-force reflex),
and Franka's reflexes (a joint past its limit, the arm touching itself) brake the arm and stop its driver publishing,
so the robot layer faults with "the arm driver isn't publishing" as on the robot; OpenSai's joint task has the
M(q) qdd_d feed-forward and a Ruckig error warns and restarts from rest; the FR3 sim's base driver runs on its own
drifting odometry and mocap is a separate reading (latency, noise, age; dropouts and stalls modelled but off until
measured) that the robot layer's localizer ties; the state senses no contact; a base target with the base driver down
is refused as the onboard server does (CommandRefused, then RobotFault); onboard/sim.py runs hb1.BaseDriver and (with
arm_q) OpenSai's controller and the Franka driver's limits. Still to measure on the robot: mocap's rate, latency,
dropout and stall rates; whether the self-collision reflex trips before contact (the sim: on contact).

The gripper (fixed 2026-11-13): the sim's hand never ended a grasp stopped 1.5-3 mm apart; now both follow
embodiments/grippers/franka_hand_behavior.yaml and report gripper_status the same way.
