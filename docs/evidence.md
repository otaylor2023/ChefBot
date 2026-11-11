# Evidence episodes: the robot side (2026-11-11)

The three-agent design (agentic-skills-exploration `docs/three_agents.md`, "Evidence") has the real agent run the
robot in explicit episodes, each recorded whole: both cameras, the robot's state, every command the robot layer
accepted, and the layer's events. This is ChefBot's part: the robot computer records its own sensors to its own disk
(the Wi-Fi link is the weak point: nothing is streamed to the laptop during an episode), the laptop's robot layer
writes what only it knows, and the laptop fetches the robot's files once the episode has ended. ASE's harness turns the
two into `evidence/ep-NNN/` (manifest.yaml, the merged robot.jsonl, runs/, DONE).

```
laptop (RealEnv / RealHost)                      robot computer (onboard server, onboard/evidence.py)
  E.begin(folder, "ep-014")  ---- episode_begin -->  ~/chefbot_evidence/ep-014/ recording:
  robot runs: RealHost writes into folder/             robot.jsonl 15 Hz, video/ 10 Hz per camera, events.jsonl
    commands.jsonl, events.jsonl, host.jsonl
  E.end(folder, "ok")        ---- episode_end ---->  stops; finishes the files; onboard_files.json last
  OE.fetch("ep-014", "~/chefbot_evidence", folder)  <-- rsync over ssh: small files, then video; verified
```

## The ops (interface/transport/onboard.py)

The onboard server's hello says `evidence: 1` (EVIDENCE_VERSION). The protocol's VERSION is unchanged: the new ops
and state fields are additive, so a new laptop still drives an old server (episode ops then fail with "an older
server: deploy the new one") and an old laptop a new server.

| op (client -> robot) | fields | reply (`type: episode`, `id`, `ok`, `error?`, `episode`) |
|---|---|---|
| `episode_begin` | `id` (request), `episode` (`[A-Za-z0-9][A-Za-z0-9._-]*`, at most 128), `meta` {note, mounts {name: {parent, T}}, arm_mount (4x4), laptop_wall_t0, ...} | the episode's status. An open episode is ended first (`superseded by <id>`); an id that exists on the robot is refused (and nothing changes) |
| `episode_end` | `id`, `episode` (or none: the open one), `reason` | its status (`state: finishing`, then `finished`); ending it again returns its status |
| `episode_status` | `id` | the recorder: `{open, dir, ffmpeg, episode: the open or last one's status}` |
| `episode_mounts` | `mounts` | none: a tracked camera mount's update (RealEnv sends the pole's as it tracks it) |

An episode's status: `id, state (recording|finishing|finished), open, dir, t, begin_wall, end {wall, t, reason},
robot_rows, state_errors, cameras {name: {frames, offered, drops, errors, error, video_stopped, stream}}`.

They go on a run's own connection (RealEnv.episode_begin / episode_end / episode_status) or on the **side channel**,
the server's websocket at path `/evidence` (EVIDENCE_PATH): any number of clients, episode ops only, no state, no
commands, no watchdog. A harness begins and ends episodes there whether or not a run is connected
(environments/real/evidence.py `begin`, `end`, `status`, `EvidenceChannel`).

When an episode ends: `episode_end`, the next `episode_begin`, `max_s` (3600 s) open, or `orphan_s` (600 s) with no
client and no episode op (`orphaned`), or the server's shutdown. A client going away (the link dropping) does not end
it: it keeps recording (rows say `client: false`; events.jsonl says `client_gone`), and the cameras stay open.

## On the robot computer: ~/chefbot_evidence/<id>/

| file | what |
|---|---|
| `onboard.json` | id, host, begin {wall, meta}, end {wall, t, reason}, config, ffmpeg, cameras, counts (rows, frames, drops, errors), video {name: {path, fps, frames, size, width_height, units}} |
| `robot.jsonl` | 15 Hz, what the onboard side knows: `t` (s since begin, the robot's monotonic clock), `t_wall`, `arm_q`, `arm_qd`, `arm_q_cmd` (the last joint goal passed on), `arm_live`, `base_pose_driver_odom` (the hb1 driver's odometry), `base_velocity`, `base_cmd` ({pose, max_vel, age_s} or {hold, age_s}), `base_driver_live`, `mocap_pose`, `gripper_width_m`, `gripper_command` (the driver's keys: {kind: grasp, speed_mps, force_n} / {kind: move, width_m, speed_mps}), `grasp_success`, `client` |
| `events.jsonl` | `t, t_wall, kind, ...`: begin, end, client_connected, client_gone, halted (the watchdog or a halt, with the reason), mounts, state_error, video_error, disk_full |
| `video/<cam>_rgb.mp4` | ~10 Hz H.264 (libx264 veryfast, crf 23, yuv420p; mpeg4 if the ffmpeg has no libx264), fragmented mp4: a file cut short by a crash still plays |
| `video/<cam>_depth.mkv` | ~10 Hz, 16-bit millimetres (gray16le), FFV1 level 3 in Matroska: lossless, one file per camera, readable up to the last frame if cut short. 0 = no depth |
| `video/frames.jsonl` | per recorded frame: `t`, `camera`, `i` (its index in that camera's two videos), `K` (3x3), `cam_to_driver_odom` (4x4, OpenCV axes: as RealEnv.camera_pose places it, from the mounts in begin's meta, the base's odometry and, for the wrist, the arm's joints read when the frame came through interface/fr3.py), `arm_q`, `odom_pose`, `state_age_s` |
| `onboard_files.json` | written last (atomically): every file's size and sha256. Its presence means the episode is finished |

Why FFV1 Matroska for depth (not a PNG sequence): lossless 16-bit like PNG, compresses about as well, but one file per
camera instead of ~36,000 files an hour (rsync's per-file cost over a weak link, and directory sizes), it needs no
image library on the robot (only ffmpeg), and Matroska stays readable when cut short. Decode with
`ffmpeg -i pole_depth.mkv -f rawvideo -pix_fmt gray16le -` (frames of H x W little-endian uint16). Without ffmpeg on
the robot computer the recorder falls back to `video/<cam>_frames/NNNNNN.npz` (rgb, depth_mm; numpy's compression):
install ffmpeg (`apt install ffmpeg`, or `pip install imageio-ffmpeg` for a static build) or set `evidence.ffmpeg`.

### Never holding up the robot

- The state is sampled by its own thread at 15 Hz (the server's state stream and the recorder share one lock around
  the MGET; a read takes about a millisecond).
- While recorded, each camera is read only by its stream thread (onboard/cameras.py `Cameras.stream`): about 10 Hz,
  or at once when a client asks; a client's `rgbd` request is answered with the stream's next frame, so the recorder
  never competes with a skill for the camera. Each camera has its own lock now (a slow one never holds up the other).
- A frame goes to its camera's writer through a bounded queue (`queue_frames`, 10): full, the frame is dropped and
  counted (`drops`), never waited for. The writer thread converts and pipes it to two ffmpeg processes (niced, `nice`).
- Commands and the 50 Hz state stream don't touch the recorder at all.
- Disk: below `min_free_gb` (2 GB) free the video stops (`disk_full`) and the state goes on.

Measured on SimRobot (fake 640x480 cameras at 15 fps, the server and recorder on a MacBook; 30 s episode):

| | rate | size |
|---|---|---|
| robot.jsonl | 15.0 rows/s | 0.34 MB/min |
| each camera's frames | 10.0 frames/s, 0 drops | frames.jsonl 0.35 MB/min (both) |
| RGB mp4 (synthetic: a smooth scene) | | 0.9 MB/min per camera (a real scene: several times that) |
| depth mkv (synthetic: 2 mm noise on every pixel) | | 81 MB/min per camera (raw is 369 MB/min: 4.5x) |
| all | | ~165 MB/min, ~10 GB/hour; finishing an episode (encoder flush, sha256) 0.1 s |

Depth dominates; its size depends on the sensor's noise (measure on the robot). Under load (a writer slowed to 0.6 s a
frame, its queue 2): frames dropped and counted on both cameras, robot.jsonl still at 15 Hz, the state stream at
50 Hz, commands reaching Redis in a few ms, a client's frame within 0.5 s (tests/onboard/test_evidence.py).

## On the laptop: the episode's folder

`environments/real/evidence.py` (`begin`, `end` write `episode.json`; the robot layer appends the rest). Times are
seconds since begin on the laptop's clock (episode.json's `wall_t0`); the robot's start ~one link latency later.

| file | written by | what |
|---|---|---|
| `episode.json` | begin / end | id, note, wall_t0, robot (begin's reply), end {wall, t, reason, robot} |
| `commands.jsonl` | RealHost | every command the robot layer accepted, as sent: `t, run, op (act / act_arm / act_joints / act_base by the row's mode, gripper_move, gripper_grasp, hold), payload ({row, mode} or the args), result (ok / halted: reason / error: ...)`. A row the same as the last (a hold re-applied each tick) is written once |
| `events.jsonl` | RealHost | `t, kind, run, detail`: run_start (with the gripper's command it started from), run_end, halt, safety_stop, link_drop (the state late past 0.4 s), link_back |
| `host.jsonl` | RealHost | each control step (15 Hz): `step, mode, target, flange_pose_odom, base_pose_odom, arm_q_cmd, layer_gripper_command, odom_in_driver` (the run's odom origin in the driver's odometry: the robot's driver-odometry poses into the run's odom) |

RealHost writes them when given the folder: `RealHost(..., evidence=folder, run=id)`, `run_real --evidence folder`,
or `CHEFBOT_EVIDENCE_DIR` (and `CHEFBOT_RUN_ID`) in its environment (how a harness hands it to each robot run, every
run its own process). A folder whose episode.json has `end` is not written to.

## Fetch

```python
from chefbot.onboard.evidence import fetch, robot_rows
fetch("ep-014", "~/chefbot_evidence", folder)                           # host tidybot01, ssh as the user has it set up
fetch("ep-014", "~/chefbot_evidence", folder, rsh="sshpass -e ssh")     # with SSHPASS in the environment
fetch("ep-014", "/path/on/this/machine", folder, host=None)             # a local robot dir (a realsim, tests)
```

- Waits up to `wait_s` for `onboard_files.json` (NotReady otherwise).
- `rsync -a --partial` twice: everything but `video/` first (`video=False` stops there: announce early), then all.
  Interrupted, run it again: it resumes. Nothing in `dest` is deleted (the laptop's files stay beside the robot's).
- Verifies every file's size and sha256 against `onboard_files.json`; a mismatch raises (fetch again).
- `delete=True`: then removes the robot's copy (`rm -rf <robot_dir>/<id>` over ssh: the only write on the robot).
  Default: kept. Writes `dest/.fetched`.
- `robot_rows(folder)` joins the robot's robot.jsonl with host.jsonl (each robot row takes the last host row at or
  before it): the evidence format's robot.jsonl (adds run, step, flange_pose_odom, base_pose_odom).

## How ASE calls it

```python
from chefbot.environments.real import evidence as E
from chefbot.onboard.evidence import fetch

E.begin(ep_dir, "ep-014", note="pick up the tongs")     # ./robot episode begin: the side channel, returns at once
env = {**os.environ, "CHEFBOT_EVIDENCE_DIR": str(ep_dir), "CHEFBOT_RUN_ID": run_id}   # each robot run's process
E.end(ep_dir, reason="fail")                            # ./robot episode end|discard: returns at once
fetch("ep-014", "~/chefbot_evidence", ep_dir, wait_s=60, video=False)   # in the background: small files, announce
fetch("ep-014", "~/chefbot_evidence", ep_dir)                            # then video; verified; DONE after
rows = robot_rows(ep_dir)                               # -> the spec's robot.jsonl
```

In a realsim the same onboard server runs behind the driver emulation (as SimRobot): `fetch(..., host=None)` from its
evidence dir.

## The same on the stand-in robot

onboard/sim.py SimRobot runs the real server with fake drivers and, now, fake cameras (`cameras`, default wrist and
pole: synthetic 640x480 RGB-D at 15 fps) and an evidence dir (`evidence_dir`, default a temp folder), so the whole
path runs off the robot. tests/onboard/test_evidence.py.

## Also: a run starts from the gripper's actual state

Before, `RobotLayer.reset()` forgot the gripper's last command, so a new run's (or an agent's next skill's) first row
re-sent "open" and dropped what the hand held (2026-11-10). Now `CommandGuard.reset_gripper` takes the last command
from the hardware (`gripper_last_command()`, chefbot/host/hardware.py): on the robot the gripper driver's Redis keys
(mode, desired width, speed, force: they persist, whoever wrote them), reported in the state as `gripper_command`
(robot_io), so nothing is sent until the run's rows disagree with it (a grasp counts as closed, a move as open), and
proprio's `gripper_command` says it from the first step. robot_io's own on-change check reads the driver's mode too
(a new server process no longer re-sends a grasp the keys already hold). A hardware that doesn't say (an older
server, a simulator without it) behaves as before.
