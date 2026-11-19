# 2026-11-18: open_fridge on the real FR3 (left door, stock fingers)

Skill: `chefbot/skills/open_fridge/fr3_fridge1_v163_stock`, run with `door=left` on the lab's French-door fridge.
Commits: dc7e4e0 .. 69ddc35 on ChefBot main (not pushed). Run logs: `runs/real/open_fridge-fr3_fridge1_v163_stock__1118-*`.

## Where things stand at the end (17:45)

- **Blocking: the Franka Hand keeps dropping its connection and coming back unhomed** (as if it rebooted):
  `UDP receive: Timeout` at 17:24, `TCP connection got interrupted` at 17:42 and 17:44. Before each drop, commands to
  the hand stall: grasps don't run, and the width it reports stays where it was. The arm stays up; the NUC↔Franka
  ethernet tests clean (0 errors, 0.09 ms). It happened with both gripper driver builds, so it looks like the hand or
  its flange connection (power + data), not the driver code. Next: with `launch.sh` up and the hand empty, press
  `o`/`c` a few times and see if it drops; check Desk for gripper errors at those times; power-cycle the arm and hand;
  check nothing on the wrist (D405 bracket or cable, printed fingers) presses on the hand's flange connection.
- **The door has opened** several times (runs 1118-163301: 85.6°; 1118-172401: est. 87°; 1118-173428: 88.5° on the
  3rd try), with the release and the arm's return to ready working in 163301 and 173428.
- **Robot computer is partly rolled back** (17:3x) to the morning's setup, to find what made the arm wobble:
  - restored: `onboard/bringup/launch.sh` (the 14:25 version: parts start one after another, no gripper homing at
    start, no `i` key; it does select ChefBot's arm driver), `onboard/cameras.py` (11-11 version).
  - kept: ChefBot's Franka arm driver (`onboard/drivers/franka`, for the force estimate), `keys.py`, `robot_io.py`.
  - put back after the rollback (17:4x): today's gripper driver and launcher (not real-time, CPU 2, 1 ms Redis pause,
    a restart never homes).
  - each file's other version sits beside it: `*.bak-1118` (morning) and `*.today-1118` (today's).
- **The robot's onboard code is older than ChefBot HEAD**: `server.py`, `evidence.py`, `stack.py`, `sim.py` predate
  bddeeb6, and its `cameras.py` is the old idle-closing one. HEAD's `cameras.py` would crash the robot's `server.py`
  (it calls `keep`/`kept`/`close_idle`). Never deploy single onboard files from HEAD without checking.

## Hardware and system problems hit

| Problem | Cause found | What was done |
|---|---|---|
| Gripper "open" stuck at 6.03 cm all afternoon | the hand had been homed with its fingers blocked; the driver cut every open to that width | launch.sh homes at start (later rolled back), `i` key re-homes (driver mode `h`), `--home-gripper`; re-homed: 7.85 cm |
| Robot status `busy` stuck at "1" | the robot's 11-11 gripper build predated the 11-13 busy/result reporting | rebuilt from HEAD (16:20) |
| Arm reflex `tau_J_range_violation`, arm dropped (16:23) | the pull's lead reached 10 cm on the seal; when the seal let go the arm lunged | lead growth capped, cut on release (660b6da) |
| Arm reflex `joint_velocity_violation` at the seal break (16:38) | handle jumped ~6 cm a step after the seal; the arm's pull-in jumped 10→18 cm in two steps, base stalled | rate limits on the hand command, pull-in, lead (87bdb40) |
| Arm driver died 3–7 s after start, 3 times (`communication_constraints_violation`, 31 packets lost) | gripper driver: a Redis loop with no sleep at RT priority 99 on CPUs 0–1, starving the arm driver on CPU 1 | pinned gripper to CPU 0 (84537fd) — made things worse, see next row |
| Network and shells froze, NUC restarted twice | gripper's RT busy loop pinned to CPU 0 starved the kernel (`sched: RT throttling activated`) | 1 ms sleep in the loop, CPU 2 (20e18c4) |
| USB controller died (`xHCI host controller not responding, assume dead`), all USB lost (cameras, base CAN, gamepad), arm faulted (16:53) | RT throttling again (gripper RT 99 at 45% on CPU 2); on this PREEMPT_RT kernel IRQ threads run at lower RT priority and can be starved | gripper driver not real-time at all (3e98003, b21cb01) |
| Gripper lost the hand mid-pull and re-homed around the handle (17:24) | hand dropped its connection, came back unhomed, the restart homed it | restarts never home (281c3f2) |
| USB: `usb 2-3-port3: Cannot enable. Maybe the USB cable is bad?` every 4 s; hub chip errors | the USB-C hub and the D405's cable: the D405 never links at USB 3 | D455 straight into the NUC (USB 3, 5000 Mb/s); D405 on USB 2 (480 Mb/s); hub's card reader resets every 10 s |
| Wrist camera stalled (`Frame didn't arrive within 5000`), then dropped off USB (17:10) | D405 cable/plug (flexes on the wrist) | replugged; cameras.py reopens a stalled stream and resets the camera after 2 failures (1800360, hand-applied to the robot's old cameras.py too; then rolled back) |
| `run_real`: "no state for 3 s" | (1) launch.sh stopped mid-drive; (2) the wrist camera missing, the server's camera open stalled the state stream | relaunch; fix the camera |
| Session processes all at nice 19 on tidybot01 | how the login session is set up (not changed by us) | noted only |
| Robot's network froze (16:28), NUC restarted | NetworkManager hung (kernel task state D), around the RT throttling | — |

Notes: the NUC↔Franka controller address is 172.16.0.12 (not 172.16.0.2). The NUC's ethernet to the Mac is
192.168.6.69 (the ssh tunnel used it since 16:57). Only the arm driver should run real-time.

## The skill: what was tried

Handle choice and aim
- `door=left|right`; Grounding DINO on the first pole view (the second is blocked by the arm), the wrist view's
  `door_bar` to aim the near finger into the seam, and a closer second look 10 cm out. `door_bar` mostly found
  nothing ("no bar-sized run", "nothing stands out") in later runs, so the aim stayed DINO's, often on the seam.
- With both handles in the open hand, the old fix shifted sideways after backing out only 4 cm: the fingers were still
  round the handles and it slammed ("throws the gripper"). Now it backs out 10 cm first, moves slower, and the next
  try keeps the correction (b9059b0).
- Retries: up to 3 grasps, each from the pre-grasp (7c949ea).

Cage decision (the handle must be behind the pads; a squeeze can't open the fridge)
- by width (2 cm rule, 29399b5) → wrongly rejected good cages (fingers stop ~6 cm, which was the 6.03 cm homing cap);
  dropped (8a6d95f).
- by how deep the bar sits in the hand (wrist camera) → accepted a bar deep in an *open* hand.
- now: fingers must have closed narrower than 7 cm (7d4096e), and the close wait only counts once they have (69ddc35).
- a tug check: if 3 cm of pull never meets 6 N, the wrist camera checks the bar is still there.

The pull (force_pull, with Franka's external force estimate from ChefBot's arm driver)
- base-only motion with a fixed arm; turning the wrist; base turning about its own centre → swung round the handle.
- following the handle's past path → lagged the arc (68 N sideways at 30°).
- arc model about the hinge, arm pulls in while the base backs up and turns (4b35cd4); turn sign was wrong (c52d637).
- hinge prior from a hand path: 0.33 m to the side, 0.12 m behind (1858c15); radial force bias walked the target in;
  deadband + model circle.
- slow (0.8 cm/s): the lead was relative to the hand and the arm's compliance ate it → target advanced at 8 cm/s on its
  own clock (451b84a) → lunge at the seal (16:23 reflex) → lead growth capped and cut on release (660b6da) → choppy
  start: each step restarted from the hand (now continues from the last command) and the lead was cut every other step
  (eased, 204845a) → seal-break reflex at 16:38 → rate limits (87bdb40) → rocking: the 8 mm "seal let go" cut fired on
  ordinary swinging → 2 cm (ed74853).
- the arm pulls in up to 22 cm, flange kept 13 cm ahead of the base; base turns 80% of the door angle.
- end: open the fingers (wait until open), back out 10 cm, joints to ready (38df3bc).

Start-up
- the base drives to `fridge_left` by mocap with the arm at ready first (ec25fc6), base-only (joints held, 0cc412f),
  waits for the base to really stop and refuses to start the skill if not there (d11def7, 51f2056).
- `fridge_left` moved twice to where the skill's base ends up (204845a's guess was wrong; 9ce21be: 2.9501, -1.4618,
  -4.72°).
- the skill's own preparation pose (0.32 m out, it reached at the door) was removed; it holds ready while it looks.

## Open questions

- Why the Franka Hand drops out (above). Until it answers reliably the skill can't run.
- Whether the arm's wobble was the gripper's RT busy loop (likely) or something else: test the arm alone (hold, float,
  ready) on the current setup.
- `door_bar` rarely finds the handles in the wrist view now; the aim relies on DINO, which lands on the seam.
- The D405 runs at USB 2 on a flaky cable; replace with a known USB 3 cable.
- Re-adding today's robot-side changes one at a time (launch.sh's homing and parallel start, cameras.py fix) once the
  hand is sorted.
