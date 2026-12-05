# Camera calibration (real robot)

> Updated 28 Nov 2026 from the root CALIBRATION.md (a plan written 28 to 30 Oct by Olivia); the calibration was
> built 2 to 6 Nov in chefbot/onboard/calibration. This version describes what exists; the plan's ChArUco
> procedure and `chefbot/environments/real/calibrate.py` were not built as written.

Status: built and run on the robot (2 to 6 Nov 2026). Both camera mounts in use come from one joint fit on
2026-11-06. Some items are still open (see the end).

All tools are in `chefbot/onboard/calibration/` and run **on the robot computer** (tidybot01), against the drivers'
Redis and the RealSenses directly, not through the laptop. Every arm move is printed and waits for Enter.

## What is calibrated

| What | Tool | Result goes to | Read by |
|---|---|---|---|
| Wrist D405 on the flange (eye-in-hand) | `joint.py` (earlier `wrist.py`, `wrist_base.py`) | `chefbot/environments/real/config.yaml` `cameras.wrist` (`parent: flange`) | `RealEnv` (`chefbot/environments/real/env.py`), `check.py`, `tcp.py`, `depth_check.py` |
| Pole D455 on the base (eye-to-hand) | `joint.py` (earlier `pole.py`) | same file, `cameras.pole` (`parent: base`) | same |
| Hand card on the flange | `joint.py` or `pole.py solve` | `cameras.pole.track.T_flange_card` | the mount tracker, `chefbot/interface/mount_track.py` |
| End-effector load (mass, centre of mass) | `load.py` | `endeffector-config_chefbot.json`, entered in Franka Desk by hand | libfranka's gravity model |
| Fingertip length (TCP) | `tcp.py touch` | `chefbot/embodiments/tidybot_fr3/robot.yaml` `body.hand_m` (0.148 m) | the workspace checks and skills |
| Mocap marker on the base | `base.py` (Jack) | `chefbot/onboard/config.yaml` `base.marker_yaw_offset_deg`, `base.marker_xy` | the onboard base frames |

Camera poses are stored as 4x4 `T` in OpenCV axes (x right, y down, z forward), each in its parent's frame. Old
results are kept as comments above each entry in `config.yaml`, with their date and residual.

Intrinsics are not calibrated: the RealSenses are factory calibrated and the tools read them from the device
(`camera.py` for calibration at 1280 x 720, `chefbot/onboard/cameras.py` for the skills at 640 x 480). Serials are in
`chefbot/onboard/config.yaml` `cameras` (wrist `323622271565`, pole `049122252230`).

## Targets

The plan's ChArUco board was not used. ArUco cards (`DICT_4X4_50`) with known geometry are used instead; their
corner layouts are in `chefbot/interface/markers.py`, shared by the calibration, the printable targets and the
mount tracker.

| Target | Ids | Size | Where |
|---|---|---|---|
| Base card | 1, 2 | 55 mm markers, 70 mm apart | first made as a hand card (too big); glued to the base by the pole on 11-03, later laid on the counter for the joint fit |
| Hand card | 4, 5, 6 | 38 mm markers, 46 mm apart | on the Franka Hand's white face, toward the pole camera |
| Loose marker | 0 | 70 mm | first wrist runs and `check.py` |
| ChArUco board | 10 to 19 | 5 x 4, 30 mm squares | printable (`targets.py`), not used in any saved run |

Print with `python -m chefbot.onboard.calibration.targets OUT_DIR` (writes `hand_markers.pdf`, `base_charuco.pdf`)
at 100% scale, check the 100 mm scale bar with a ruler, and glue flat to cardboard or foam board. A card of known
size matters: with a single marker of fitted size, the camera's offset along its view axis trades off against the
size (on 11-02 and 11-03 this made the early wrist results unreliable).

## Before calibrating

- Bring-up as in `chefbot/onboard/bringup/README.md`: `launch.sh` (or `arm.sh`, which is just the arm driver and
  OpenSai). Tools that need the cameras must run with the onboard server stopped (`arm.sh`), since the server holds
  them. `launch.sh` / `arm.sh` keys: **r** ready position, **f** float the arm, **h** hold.
- The arm moves through `arm.py`: slow joint moves over Redis to OpenSai's joint task, each confirmed, recorded only
  once the arm is still. Every move's joint path is checked against the robot's keep-outs (the pole, the pole
  camera's clamp, 5 cm above the base plate; `body:` in `robot.yaml`) through `chefbot/interface/workspace.py`, and
  goes around through a waypoint when the straight way is not clear.
- `survey.py` looks at candidate spots on the base with the wrist camera to choose where a card could live; its
  precomputed views are in `survey_poses.json`.

## Procedure as used now: joint fit (both cameras)

`joint.py` solves the wrist camera on the flange, the pole camera in the arm base, the hand card on the flange and
the counter card in the arm base in one Levenberg-Marquardt fit over every corner's reprojection in both cameras.
This replaced separate calibrations because, done apart from views behind the arm, the two cameras disagreed by
2.5 cm where the skills look and the hand knocked a cap over.

1. Lay the base card on the counter where the skills' objects lie.
2. Take the arm to the ready position (**r**), then check the wrist camera sees both markers:
   `python -m chefbot.onboard.calibration.wrist_base look`.
3. Record about 16 views around the card (Enter once), then it solves:
   `python -m chefbot.onboard.calibration.joint record out.json`
4. Re-solve without the robot, leaving out bad views:
   `python -m chefbot.onboard.calibration.joint solve out.json --skip 3 7`
5. It prints both camera poses (as `config.yaml` takes them), the hand card on the flange, residuals per camera and
   the difference from the current config. Copy into `config.yaml` by hand; nothing writes it automatically.

Result in use (2026-11-06, 23 views, `data_2026-11-06/joint.json`): wrist 3.29 px rms, pole 0.81 px rms. It moved
the wrist 15 mm / 2.8 deg and the pole 6.4 mm / 0.9 deg from their separate calibrations.

## Separate calibrations (still available)

- **Wrist, loose marker** (`wrist.py`): `look [--pose skills|ready|forward]`, then
  `record out.json --dict DICT_4X4_50 --id 0 --size <measured m>` orbits the camera around the marker (tilts, wrist
  rolls, near and far views), then `solve out.json [--skip ...] [--size ...]`. Hand-eye in numpy (Park start, then
  reprojection least squares), since OpenCV 5 has no `calibrateHandEye`.
- **Wrist, base card** (`wrist_base.py`): `record out.json` (from the survey's saved view) or
  `record out.json --from-here` (from where the arm is, seeing both markers), about 10 to 16 views 0.25 to 0.45 m
  away, up to 35 deg off; `solve out.json`. The wrist turns at most 100 deg (the camera's cable).
- **Pole, hand card** (`pole.py`): `look` (no motion), `record out.json --card` (moves to a start pose facing the
  camera, then shifts and turns the hand), `solve out.json`. Gives the camera and `T_flange_card`. This matches the
  plan's "board on the flange" method, with the card on the hand's face instead of a bracket. Recalibrate this way
  if the pole camera is moved (done on 11-05 after it was).

## The pole camera's mount tracker

The pole camera's clamp is not very stable, so `cameras.pole.track` makes `RealEnv` keep its pose current from the
hand card in its frames (`chefbot/interface/mount_track.py`): rotation only at first, the full pose once the hand
has been seen spread 3 cm both ways. `python -m chefbot.onboard.calibration.pole track-test [--save F]` runs it on
the real camera and arm from a pose knocked 2 cm and 1 deg; on 11-03 it came back to 4.3 mm, 0.44 deg.
Unit tests: `chefbot/tests/onboard/test_mount_track.py`.

## Checks

- **Residuals**: every solve prints reprojection rms and per-view errors; `--skip` drops views that disagree.
- **Marker touch** (`check.py`): `python -m chefbot.onboard.calibration.check [--cameras wrist pole] [--size 0.070]`.
  Each camera finds the loose marker, the fingertips go to 10 cm then 1 inch from it and back. With both cameras it
  prints how far apart their estimates are (21 mm on 11-03 before the joint fit).
- **Depth vs colour** (`depth_check.py`): `python -m chefbot.onboard.calibration.depth_check [--cameras wrist pole]`.
  Compares each camera's depth with what a card's PnP pose says it should read. Nothing moves.
- **Frames vs driver** (laptop, read-only): `python -m chefbot.environments.real.check [--frames]` checks the arm's
  control point offset against OpenSai and saves a frame per camera.

## Other calibrations here

- **Load** (`load.py`): `record out.json [--resume]` over 14 still poses, then
  `solve out.json --desk-mass M --desk-com X Y Z --tcp-z 0.13065 --json endeffector-config_chefbot.json`. Fits the
  missing mass from joint torques minus libfranka's gravity model, no scale. With the printed fingers
  (`fingers_run2_final`, 11-06): 0.86 kg; centre of mass from geometry, since the fit's is unreliable.
- **Fingertips** (`tcp.py`): `python -m chefbot.onboard.calibration.tcp touch [--touches 3] [--on counter|card]`.
  Presses the fingertips onto the counter near the card and fits force against height to find contact. Result
  0.148 m (three touches 0.1474 to 0.1482).
- **Mocap marker** (`base.py`, Jack, 11-03): `record <move>.jsonl` for forward, back, left, right and a left spin,
  driven with `chefbot/onboard/bringup/gamepad.sh --one-axis`, then `solve --forward ... --spin ...`. Logged in
  `docs/hardware-tests.md` (HT-1a). Tests: `chefbot/tests/onboard/test_base_calibration.py`.

## Saved data

Each `data_<date>/` folder in `chefbot/onboard/calibration/` holds the raw recordings (joints, averaged corners,
intrinsics) so any solve can be rerun off the robot:

- `data_2026-11-02/`: first wrist run on the loose marker (`wrist.json`, 14 poses; provisional, 11 used), the wrist
  intrinsics, a `look.png`, and two load recordings plus the raw Desk file from them.
- `data_2026-11-03/`: wrist reruns (`wrist.json`, `wrist_one_distance.json` showing the size trade-off,
  `wrist_base.json` on the base card), pole runs (`pole.json` loose marker, `pole_card.json` hand card), and two
  mount-tracker track-tests.
- `data_2026-11-05/`: `pole_card.json`, the pole recalibration after the camera was moved (17 poses).
- `data_2026-11-06/`: `joint.json` (the fit in use), `wrist_base.json` (10 views, `--from-here`), `load.json` with the
  printed fingers.

`endeffector-config_chefbot_guess.json` was the starting Desk file; `endeffector-config_chefbot.json` is current.

## Open or unverified

- **TCP mismatch**: `robot.yaml` `hand_m` is 0.148 m by touch, but the Desk file and OpenSai's control point
  (`chefbot/embodiments/arms/fr3.yaml` `driver.control_point`, 0.13065 m) still use the stock fingers' value;
  the load commit leaves TCP and inertia "unchanged until the pads are measured".
- `fr3.yaml`: TODO(verify on the robot) that `chefbot.environments.real.check` agrees with OpenSai's control point.
- **Pole height**: the pole pose is in ChefBot's base frame through `chefbot/config/robot_tidybot_fr3.yaml`
  `arm_mount` (0.335 m, the sim base), but the real plate is 0.44 m up, so the camera's z is 0.105 m low in that
  frame (exact relative to the arm). `robot.yaml` also has a TODO(sim vs real): the sim's pole camera sits much
  higher (1.55 m) than the real one (about 1.03 m, looking only slightly down).
- **Wrist depth**: `depth_check.py` was written after a hand-eye check put an object 3 to 4 cm too low by the wrist's
  depth while both cameras agreed sideways. No saved result shows this resolved.
- The wrist residual in the joint fit (3.29 px) is much higher than the pole's (0.81 px).
- No unit tests for the camera solves; their accuracy claims (about 1 mm, 0.1 to 0.25 deg) come from synthetic
  checks described in the commit messages.
- `pole.py`'s docstring still says the hand card is ids 1, 2; it now uses 4, 5, 6 (`markers.HAND`).
- Redo `joint.py` after anything bumps a camera, the base card moves, or the fingers change.
