"""Wire protocol between envs/real (RealEnv, on the computer running the robot layer) and the
onboard server (chefbot/onboard, on the robot): the Env's operations, as msgpack dicts
(protocol.pack / unpack).

Robot -> client:  "hello" once (cameras, limits, frames: the frames channel's path), then "state" at a fixed rate;
                  "rgbd" replies; "halted" when the watchdog or a halt stopped the robot; "error" (with `op`: the
                  command it refused).
Client -> robot:  commands, fire-and-forget, each holding until the next; "heartbeat" while idle;
                  "rgbd" requests, answered by id; "cameras_keep" (its list ignored: like a command or a frame request it starts the run, whose cameras are
                  all open until the client disconnects).
Frames (FRAMES_PATH): the side channel for "rgbd" requests and replies, so a ~2 MB frame never delays the state stream
on the client's connection. Each reply carries `state`, the robot's state at the frame's capture (arm_q, odom_pose,
mocap_pose, ..., t): the client poses the camera by it.
Evidence episodes (EVIDENCE_VERSION, told in "hello" as `evidence`; docs/evidence.md): "episode_begin" / "episode_end" /
"episode_status", answered by id with an "episode" reply, "episode_mounts" (fire-and-forget), on the client's connection
or on the side channel EVIDENCE_PATH (any number of clients, episode ops only: no state, no commands, no watchdog). While
an episode is open the robot computer records its cameras and state to its own disk (onboard/evidence.py).
"""

from __future__ import annotations

VERSION = 1

# client -> robot
HELLO = "hello"
HEARTBEAT = "heartbeat"
ARM_JOINTS = "arm_joints"  # q: joint targets (rad)
ARM_POSE = "arm_pose"  # position (3,), orientation (3, 3): the arm controller's point, arm base frame
GRIPPER = "gripper"  # closed: bool (a grasp, or a move to full width, at the onboard config's speed and force)
GRIPPER_MOVE = "gripper_move"  # width (m), speed (m/s): libfranka's move
GRIPPER_GRASP = "gripper_grasp"  # speed (m/s), force (N): libfranka's grasp
BASE_TARGET_ODOM = "base_target_odom"  # pose: (x, y, yaw) in the base driver's odometry, max_vel: (vx, vy, vyaw); needs
# the driver only (the client ties odometry to mocap itself: robot/localization.py)
BASE_HOLD = "base_hold"
HALT = "halt"
RGBD = "rgbd"  # id, camera
CAMERAS_KEEP = "cameras_keep"  # cameras: (older clients') names to hold open; the run's cameras are all open anyway
FRAMES_PATH = "/frames"  # the frames channel's websocket path: rgbd requests only (told in "hello" as `frames`)
CAPTURE_STATE_KEYS = ("arm_q", "arm_qd", "odom_pose", "odom_velocity", "mocap_pose", "mocap_valid", "mocap_fresh", "mocap_age_s")

# Evidence episodes (on the robot computer's disk; onboard/evidence.py). Each answered with an EPISODE reply carrying the
# request's id: {type: episode, id, ok, error?, episode: the status (id, open, dir, t, frames, drops, ...)}.
EVIDENCE_VERSION = 1
EVIDENCE_PATH = "/evidence"  # the side channel's websocket path
EPISODE_BEGIN = "episode_begin"  # id (request), episode (its id: [A-Za-z0-9._-]), meta: {note, mounts {name: {parent, T}},
# arm_mount (4x4: the arm base on the base), laptop_wall_t0, ...}; an open episode is ended first ("superseded")
EPISODE_END = "episode_end"  # id, episode, reason: recording stops; the files are finished in the background
EPISODE_STATUS = "episode_status"  # id: the open episode (or the last one), and the recorder's counts
EPISODE_MOUNTS = "episode_mounts"  # mounts: {name: {parent, T}}: a tracked camera mount's update (no reply)
EPISODE_OPS = frozenset({EPISODE_BEGIN, EPISODE_END, EPISODE_STATUS, EPISODE_MOUNTS})

COMMANDS = frozenset({ARM_JOINTS, ARM_POSE, GRIPPER, GRIPPER_MOVE, GRIPPER_GRASP, BASE_TARGET_ODOM, BASE_HOLD, HALT})

# robot -> client
STATE = "state"
HALTED = "halted"
EPISODE = "episode"  # the reply to an episode op
ERROR = "error"
