# ChefBot's Franka Hand driver

OpenSai's gripper driver (`~/OpenSai/drivers/FrankaPanda/redis_driver/gripper.cpp`, OpenSai 06a52b3), copied here
and changed so the hand never moves on its own when a command fails or the driver restarts. Same Redis keys
(`opensai::FrankaRobot::gripper::*`) and config (OpenSai's `config_folder/default_config.xml`: the robot's IP), so
robot_io, launch.sh's o / c / [ / ] keys and everything else work as before. OpenSai's own driver is untouched.

What's different:

- **A refused command doesn't end it.** libfranka refuses a command now and then ("libfranka gripper: Command
  failed!"); OpenSai's driver then exited, and launch.sh stopped the whole robot with it (2026-11-11: a hand-guided
  demonstration cut off at 69 s). Here the refused command is reported (the driver's log, and
  `opensai::FrankaRobot::gripper::error`: `<unix time> <mode> <width> <what>`; robot_io's state `gripper_error`)
  and dropped, without a retry: the fingers stay as they were, and the next command is tried as usual.
- **A restart doesn't move the fingers.** OpenSai's driver homes the hand (a full open and close) and then opens it
  every time it starts, which drops whatever the hand holds. This one homes (and opens) only when the hand needs it:
  libfranka reports max width 0 until the hand is homed after a power-up (or `--home`). Otherwise it leaves the
  fingers where they are and takes the last command in Redis as its current one, without executing it (a move
  target the fingers aren't at becomes their current width: the hand's real state); `grasp_success` comes from the
  hand's own `is_grasped`.
- **Kept running.** `launch_gripper.sh` starts it again 2 s after it exits (a lost connection to the hand still ends
  it), with no homing, so launch.sh only sees the gripper stop if the launcher itself does.

Stopping: Ctrl-C of launch.sh (or launch.sh stopping everything) sends the driver SIGINT, and it releases the hand
(stop(), as OpenSai's always does). SIGTERM (`pkill -f chefbot_gripper_driver`, a restart) and a crash leave the hand as
it is, holding what it holds, and launch_gripper.sh starts the driver again.

Build on the robot computer (once, and after a change): `chefbot/onboard/drivers/gripper/build.sh`
(`OPENSAI_DRIVER_DIR`: OpenSai's FrankaPanda redis_driver folder, for its headers, config and libfranka build).
launch.sh uses this driver when it's built, else OpenSai's.

On the onboard computer, run `python -m chefbot.onboard.gripper_recovery` for a JSON snapshot.
On a restarted stock hand, `homed: false` means the driver assumed a 78 mm opening limit.
The actual finger gap is `width_m`. Once the fingers are empty and have room for their
full stroke, an agent can run `python -m chefbot.onboard.gripper_recovery --rehome-empty`.
It waits for the homing cycle and verifies the final opening against the measured maximum.
A driver that predates calibration reporting returns `homed: null`.

Use `--release` to make one opening attempt without homing. It compares the
reported gap with the measured maximum (78 mm fallback on an unhomed restart)
and verifies the resulting width. A later explicit retry issues a fresh move.
