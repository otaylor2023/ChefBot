# ChefBot Navigation Tools: Implementation Spec (v0.4, updated to the code)

> Updated 28 Nov 2026 from the root `NAV_SPEC.md` (last changed 30 Oct 2026 by Olivia) to match the code; see the original for the first design.
> Sections that are still plans are marked "(not built)". Paths are relative to the repo root unless they start with `chefbot/`.

## 1. Goal

Build the navigation tool layer the ChefBot cooking agent (an LLM calling tools) uses to move a mobile manipulator around a kitchen. Development happens in simulation, but **the agent must be environment-agnostic**: the same agent code runs against RoboCasa, the symbolic kitchen and the real robot, with only the env backend swapped. An Isaac backend is still a placeholder (not built).

Exploration/mapping is **out of scope for this spec**: maps are generated from simulator ground truth (RoboCasa) or from a hand-written spec (the real kitchen) and loaded from files (§11). Object maps built by the cameras exist separately (`chefbot/perception/`, `chefbot/environments/robocasa/object_map.py`) and are not covered here.

Navigation is two-stage:
- **Coarse, `go_to(place)`**: room scale, from the map. Gets the robot near a fixture (or in front of a mapped object) with it in view. ±10 cm / ±10° is fine.
- **Fine, `detect` → `nearby` → `align(id)`**: last-meter scale, from what the robot currently sees. Positions the base so a specific detected item is within arm reach. ±2 cm target.

## 2. Architecture: agent / robot / env

The agent decides, the robot plans and controls, the env actuates.

```
+---------------- AGENT (env-agnostic) ----------------------------+
| chefbot/agent: tool registry, tools, map (semantic), detections, |
| nearby view, kitchen belief; chefbot/agents: agent definitions   |
+---------------+--------------------------------------------------+
                | RobotAPI: go_to_pose, align_to_point, wait, get_status,
                | stop, get_base_pose (+ manipulation, MANIP_SPEC) + Detector: detect
                | in-process, or RemoteRobot over websocket (agent <-> robot hop)
+---------------+------------------------------- ROBOT (env-agnostic) --+
| chefbot/robot: occupancy grid, footprint space, A*, standoff poses,   |
| arm IK / reachability, base controller and guard, localization,       |
| motion thread                                                         |
+---------------+-------------------------------------------------------+
                | Env API: set_base_velocity / set_base_target, get_state,
                | wait_for_next_tick(dt), ...   always in-process
     +----------+-------------+----------------------+----------------------+
     v                        v                      v                      v
environments/robocasa   environments/symbolic   environments/real       environments/isaac
physics, GT detector,   no physics; its own     RealEnv: a client of    placeholder,
map builder             RobotAPI + Detector     the onboard server      README only (not built)
                                                (websocket, robot hop)
                                                        |
                                                chefbot/onboard on the robot
                                                computer: drivers over Redis
```

The symbolic kitchen implements `RobotAPI` and `Detector` directly (`SymbolicRobot`, `SymbolicDetector`), without the robot layer, for fast agent evals. The real robot has a second network hop below the env: `RealEnv` (on the laptop, next to the robot layer) sends the Env's operations to the onboard server on the robot computer (`chefbot/interface/transport/onboard.py`). The fast loops stay on the robot, in its own drivers: the base drives to pose targets itself (`Env.set_base_target`) and the arm's Cartesian controller follows flange poses (`Env.set_arm_pose_target`).

A second path to the robot exists beside `RobotAPI`: skills. A robot-api-v1 skill is a function in the agent's process on the `RobotAPI` (all of this spec's tools are now such skills, §9); a chefbot-v1 skill is a sandboxed program speaking `chefbot/interface/skill_api.py` to an episode host (`chefbot/runtime/episode.py`); a host-v1 skill runs in the agent's process on the real robot's host. See `chefbot/skills/__init__.py`.

Rules (enforced by tests, §12):
1. **The agent knows no geometry of the robot.** No footprint, no arm kinematics, no occupancy grid, no paths. It chooses *goals* (poses, object IDs); the robot layer decides how to get there.
2. **Controllers, planning, and kinematics live in the robot layer (`chefbot/robot/`), never in an env.** Envs only accept low-level commands and report state. (The real robot's own drivers, below the env, have their own base and arm controllers; the robot layer still plans and checks every target.)
3. **The robot layer runs in the same process as the env**, so ChefBot's control loops never cross the agent hop. If the agent is remote, only high-level calls go over the wire. On the real robot the env itself talks to the onboard server, which streams state and passes commands through.
4. **`chefbot/agent/`, `chefbot/robot/`, `chefbot/interface/` and `chefbot/grasping/` import no simulator or hardware library** (robosuite, robocasa, isaaclab, isaacsim, omni) and never import `chefbot.environments`. Exception: `robot/kinematics/` and `robot/arm/ik.py` may import `mujoco`/`mink` to load the arm's MJCF (a robot description, not the simulator).
5. **Everything crossing a boundary is a plain serializable type** from `chefbot/interface/`. No sim handles, no env-specific names.
6. **Env-specific knowledge stays in the env** (e.g. the RoboCasa-name ↔ ChefBot-label table in `chefbot/environments/robocasa/detector.py`).
7. **Two agent↔robot transports, same API:** in-process, and `RemoteRobot` / `RemoteDetector` over websocket + msgpack-numpy (openpi-style). The RoboCasa integration tests run over both.

## 3. Environments

- **RoboCasa** (robosuite + MuJoCo). Runs on macOS (Apple Silicon); no NVIDIA dependency in agent, robot, or RoboCasa backend. The robot is RoboCasa's `PandaOmron`: its base is holonomic with velocity actuators. The base joints have heavy friction, which `RoboCasaEnv` cancels with a feedforward term so `set_base_velocity` delivers what was asked for. Localization is sim ground truth.
- **Symbolic** (`chefbot/environments/symbolic/`): a kitchen without physics, for agent evals; task files' `symbolic:` section sets the scene, injected failures and disturbances.
- **Real** (`chefbot/environments/real/`): tidybot01, a TidyBot++ base with a Franka FR3 and the Franka Hand. Localization is mocap: `EnvState.localization` carries the mocap reading, and the robot layer ties the base's odometry to the world with it (`chefbot/robot/localization.py`) and refuses to drive while mocap is lost (`not_localized`).
- **Isaac** (`chefbot/environments/isaac/README.md`): placeholder only (not built).
- **Python:** 3.10+, type hints throughout. Dependency sets via pyproject extras: `chefbot[agent]` (nothing beyond the base install), `chefbot[robot]` (mujoco, mink, coal, ompl), `chefbot[robocasa]`, `chefbot[onboard]` (redis, pyrealsense2: the robot computer only), `chefbot[dev]`. robosuite and robocasa are installed from source (README).

Note: VoLo (NVIDIA, 2026) found open-vocab vision models and sim-trained VLA checkpoints transfer poorly in MuJoCo-rendered scenes. The RoboCasa agent still uses the ground-truth detector; real perception (YOLOE through the vision server, `chefbot/runtime/vision_server.py`, into `chefbot/perception/kitchen_map.py`) runs on the real robot, which is why this split exists.

## 4. Repo layout

The parts this spec covers, plus what grew around them (MANIP_SPEC §9 has the manipulation files):

```
chefbot/
  interface/                  # shared; numpy + msgpack only
    types.py                  # Pose2D, Detection, MotionResult, MotionStatus, EnvState, LocalizationReading, RGBD, ToolResult, ...
    robot_api.py              # RobotAPI ABC and capabilities (§5.1)
    detector.py               # Detector ABC (§5.2)
    env.py                    # Env ABC (§5.3)
    clock.py, observer.py     # run time; what a step checker may look at (AGENT_SPEC.md)
    workspace.py, fr3.py      # the FR3's limits and the robot's own body, in numpy
    skill_api.py              # the robot as a sandboxed skill sees it (chefbot-v1)
    transport/
      protocol.py             # message schema, msgpack-numpy codec
      client.py               # RemoteRobot(RobotAPI), RemoteDetector(Detector)
      server.py               # RobotServer: serves a RobotAPI + Detector over websocket
      onboard.py              # RealEnv <-> onboard server protocol
  robot/                      # our robot software stack; env-agnostic; runs next to the env
    robot.py                  # Robot(RobotAPI), built on any Env
    motion.py                 # motion thread, preemption, status
    localization.py           # odometry tied to the world by mocap / ground truth
    safety.py                 # BaseGuard, base/arm interlocks
    config.py                 # RobotConfig (robot.yaml + the arm and gripper it names)
    nav/
      grid.py                 # OccupancyGrid, with heights and heading zones (§6.1)
      footprint.py            # FootprintSpace: the grid grown by a non-circular footprint per heading (§6.1)
      astar.py                # AStarPlanner (§6.2)
      heading_plan.py         # paths clear for the footprint at the heading along them (§6.2)
      goal.py                 # goal snapping + standoff-pose selection (§6.3)
      base_controller.py      # path following -> base velocity or pose targets (§6.4)
      speed.py                # speed cap from the free space ahead and the measured stop (§6.4)
    kinematics/
      assets/fr3_kinematics.xml  # FR3 MJCF (MuJoCo Menagerie)
      reachability.py         # ReachabilityChecker (§6.5)
      collision.py            # arm collision model and depth-camera world (MANIP_SPEC)
    arm/                      # ik.py, arm_controller.py, gripper.py (MANIP_SPEC)
    skills/                   # pick, place, pour, tool_use (MANIP_SPEC)
  agent/                      # env-agnostic; no robot geometry
    config.py                 # AgentConfig: an agent.yaml's settings (§10)
    world/
      map.py                  # semantic map: fixtures + objects, rough locations (§7.1)
      detections.py           # latest detection results (§7.2)
      nearby.py               # nearby view: visible + not-visible items (§7.3)
      kitchen.py              # the agent's belief: door / burner states, where objects are (KITCHEN block)
    tools/
      nav.py                  # go_to, detect, nearby, align, wait, get_status, stop, get_pose (§8)
      manip.py                # MANIP_SPEC tools
      registry.py             # tool schemas + dispatch (§9)
      plan_tools.py, time_tools.py  # the plan loop's tools (AGENT_SPEC.md)
    harnesses/plan_loop/, loop/, plan/, check/, events/, logging/  # the agent loop (AGENT_SPEC.md)
  agents/                     # agent definitions: <name>/agent.yaml + prompts/ (kitchen_planner, real_kitchen, real_arm)
  tools/                      # tools that do not move the robot, one yaml each (perception/, motion/, plan/, time/)
  skills/                     # skills, <name>/<version>/ (skill.yaml + main.py); the robot-moving tools are robotapi_v1 skills
  environments/
    robocasa/
      env.py                  # RoboCasaEnv(Env)
      detector.py             # GroundTruthDetector(Detector) + name table
      build_map.py            # RoboCasa scene -> maps/robocasa_layoutNNN_styleNNN/
      serve.py                # Robot(RoboCasaEnv) + GroundTruthDetector, in-process or behind RobotServer
      config.py               # RoboCasaConfig (config/envs/robocasa.yaml)
      ...                     # proposers, fixture actuator, spawner, kitchen state (MANIP_SPEC §6)
    symbolic/                 # world.py, robot.py (SymbolicRobot), perception.py (SymbolicDetector), kitchens/
    real/
      env.py                  # RealEnv(Env): client of the onboard server
      build_map.py            # maps/<name>/spec.yaml -> the map files
      host.py                 # the real robot as a skill episode host
      agent_world.py          # the real robot as an agent's world for chefbot-v1 skills
      check.py, config.yaml, up.sh, desk.sh
    isaac/README.md           # placeholder (not built)
    success.py                # task success from ground truth
  onboard/                    # runs on the robot computer: server.py, drivers, cameras, mocap, calibration, bringup/
  embodiments/                # what the robot is: tidybot_fr3/, panda_franka/, arms/, grippers/, twin/, whole-body controller
  runtime/                    # runs skills: episode.py (sandbox), run_real.py, agent_skills.py, models.py, vision_server.py
  perception/                 # the real kitchen's object map from the cameras
  grasping/                   # env-agnostic grasp geometry (handle.py)
  config/
    robot.yaml                # sim robot: footprint, control, gains, limits, tolerances, standoff, IK, arm, planning
    robot_real.yaml, robot_tidybot_fr3.yaml, robot_franka_hand.yaml  # extend robot.yaml
    envs/robocasa.yaml        # scene/layout, cameras, physics, grid build, objects, server host/port
  jobs/                       # the agent's jobs (task files)
  scripts/
    demo_nav.py               # scripted trace; --env robocasa | --remote ws://host:port
    demo_manip.py, run_agent.py, real_nav.py, real_map.py, ...
  tests/
    agent/                    # FakeRobot + FakeDetector; no sim installed
    robot/                    # FakeEnv; no sim installed
    transport/
    environments/robocasa/    # integration (marked robocasa)
    environments/symbolic/, agents/, skills/, onboard/, perception/, grasping/, embodiments/, tools/
    test_boundaries.py
maps/                         # one folder per map (maps/README.md): grid.npy, grid.yaml, heights.npy, semantic_map.yaml, ...
```

## 5. Interfaces

### 5.1 RobotAPI (what the agent calls)

```python
class RobotAPI(ABC):
    def capabilities(self) -> frozenset[str]: ...           # base, grasp, articulate, appliances, ...; tools need them
    def go_to_pose(self, goal: Pose2D) -> None: ...          # non-blocking; robot plans + drives
    def align_to_point(self, target: np.ndarray) -> None: ... # non-blocking; robot picks a reachable
                                                              # standoff pose around target (world xyz), plans + drives
    def wait(self, timeout_s: float | None = None) -> MotionResult: ...  # None = until motion ends
    def get_status(self) -> MotionResult: ...                # non-blocking snapshot
    def stop(self) -> None: ...                              # preempts any motion (base and arm), callable anytime
    def get_base_pose(self) -> Pose2D: ...                   # world frame; x, y (m), yaw (rad)
    # + pick, place, actuate_fixture, set_power, use_tool, get_held (MANIP_SPEC §4.4)
```

- `stop_base` became `stop` (MANIP_SPEC): it halts the base and the arm.
- `MotionResult.status`: `idle | moving | success | stopped | blocked | no_path | unreachable | timeout | error | not_localized`, plus the manipulation statuses (MANIP_SPEC §4.4); also `final_pose`, `message`, and `data` (extra facts, e.g. `{"scripted": true}`).
- Starting a new motion while one is running preempts the old one (old result: `stopped`).
- `wait` with a timeout that expires returns `status="moving"`; motion continues.
- Yaw is radians in the interface; degrees only at the LLM boundary.
- `Robot.go_to_pose` also takes `approach_m` (a straight final approach, used by the real robot's park stances); it is not part of the ABC.

### 5.2 Detector

```python
class Detector(ABC):
    def detect(self, classes: list[str]) -> list[Detection]: ...
# Detection: label, position_world (3,), confidence, near_point_world (3,) | None, state | None, in_gripper
```

- Looks through the shoulder camera from the robot's current pose.
- Takes ChefBot labels only; each env maps them internally.
- `near_point_world`: for something too big to work on at its middle (a long counter), the free flat spot nearest the robot; `align` goes there. `state`: `open`/`closed` for doors and their handles, `on`/`off` for burners. `in_gripper`: seen inside what the gripper holds.
- **RoboCasa: `GroundTruthDetector`** (`chefbot/environments/robocasa/detector.py`) returns world positions of sim objects whose label matches `classes` **and that are visible**: inside the shoulder camera frustum and not occluded (raycast). It looks past the robot's own arm and skips the held object.
- **Symbolic: `SymbolicDetector`.** **Real:** no `Detector` behind the RobotAPI tools yet; the real kitchen's perception is YOLOE through the vision server into `chefbot/perception/kitchen_map.py`, used by the host-v1 `find` skill.
- **Later (not built):** an `OpenVocabDetector` (open-vocab detection + depth to a world point) behind this interface for the agent's tools.

### 5.3 Env (what the robot layer calls; low-level only)

```python
class Env(ABC):
    def get_state(self) -> EnvState: ...   # base pose (odometry), velocity, base_in_contact, time, arm, gripper, localization
    def set_base_velocity(self, vx: float, vy: float, vyaw: float, frame: str = "world") -> None: ...
    def set_base_target(self, pose: Pose2D, max_vel) -> bool: ...  # a base that drives to poses itself; False: not supported
    def set_arm_joint_targets(self, q: np.ndarray) -> None: ...
    def get_camera_rgbd(self, cam: str) -> RGBD: ...
    def wait_for_next_tick(self, dt: float) -> None: ...  # sim: step physics by dt; real: sleep to the next tick
    # + set_arm_pose_target, set_gripper, gripper_move, gripper_grasp (MANIP_SPEC §4.1)
```

- Envs contain no ChefBot controllers or planning. `wait_for_next_tick(dt)` is the only notion of time on the interface, which is what lets identical robot-layer code run in sim and on hardware.
- `EnvState.base_pose` is odometry in the env's frame; `EnvState.localization` is an external localizer's reading (mocap; None when the env has none, and odometry is then the world).
- Real env: `RealEnv.wait_for_next_tick` paces the loop on the wall clock (it sleeps to the next tick, or not at all when running late), and raises if the onboard server held the robot.

## 6. Robot layer (`chefbot/robot/`)

### 6.1 OccupancyGrid and footprint space
- Loaded from a map folder (`maps/README.md`): `grid.npy` + `grid.yaml` (resolution, origin), with optional `heights.npy` (each obstacle's top above the floor; `inf` for walls) and `heading_zones.yaml` (where the base may only face some ways). `is_free`, `world_to_cell`, `cell_to_world`.
- Planning uses a `FootprintSpace` (`robot/nav/footprint.py`): the grid grown by the robot's footprint turned to each heading band, plus `safety_margin`. From `heights`, only the parts of the robot lower than an obstacle's top count against it (a counter top blocks the base plate, not an arm held higher). The footprint defaults to a circle of `footprint_radius` (`robot.yaml`); the real robot passes its plate outline and arm.

### 6.2 AStarPlanner
- 8-connected A*, Euclidean heuristic, line-of-sight shortcutting. Raises `NoPath`. Final waypoint carries goal yaw; intermediate yaws interpolate.
- For a non-circular footprint, `robot/nav/heading_plan.py` plans a path that is clear at the heading the base will have along it (it turns from its start heading to the goal's in proportion to the way gone).

### 6.3 Goal handling
- **`go_to_pose`:** if the goal is in collision, snap to the nearest free cell within `snap_radius` (keep goal yaw); else `no_path`. The agent's approach poses are rough by design, so this is expected. A drive that starts inside the map's obstacles (a sim spawn) first leaves straight to the nearest clear pose within `escape_collision_m` (0.3 m in sim, 0 on the real robot, which refuses).
- **`align_to_point`:** sample candidate base poses on rings around the target (`standoff.min` to `standoff.max`, `rings` x `angles`), yaw facing the target. Keep those clear for the footprint at their heading AND reachable (§6.5). Pick the lowest A* cost from the current pose, with `standoff.closeness` favoring closer stances. None valid: retry slightly toward the robot, then `unreachable`.

### 6.4 Motion thread, BaseController and BaseGuard
- Each motion runs on a dedicated thread (`robot/motion.py`). Each tick: check preempt flag → `env.get_state()` → localization update → P control on position, yaw interpolated → velocity/accel limits → `env.set_base_velocity` (or a moving pose target through `env.set_base_target` on a base that drives itself) → `env.wait_for_next_tick(dt)`.
- `BaseGuard` (`robot/safety.py`) stops the drive when the footprint reaches an obstacle on the map, when localization is lost, when the base leaves its fence, or when the arm moves while the base drives; the drive loop also stops on contact. With a stop model, speed is capped so the base can always stop in the free space ahead (`robot/nav/speed.py`, from the real base's measured stop).
- Ends with `success` (within tolerance), `stopped` (preempted), `blocked` (contact, path deviation > threshold, or the guard), `not_localized`, or `timeout`. Velocity is always zeroed on exit.
- Before driving, the arm goes to its driving posture (MANIP_SPEC §5.3).
- Safety stops are independent of the agent.

### 6.5 ReachabilityChecker
- `is_reachable(base_pose, target_world) -> bool` using the arm's MJCF (the FR3's, `robot/kinematics/assets/fr3_kinematics.xml`; the sim Panda has the same links) and the arm mount transform from `robot.yaml`. It shares the IK model with execution (`robot/arm/ik.py`).
- Stricter than v0.4's position-only check: the gripper must also reach `reach_clearance` (0.20 m) above the target (or in front of it, for targets above `top_down_max_height`, 1.2 m), so a stance leaves room for the pregrasp and the lift. `can_touch` keeps the position-only check (used to open doors and turn knobs).
- **TCP:** `tcp_offset` is gone. The TCP is the gripper's grip point from `embodiments/grippers/<gripper>.yaml` (`tcp`: offset and yaw from the flange; Robotiq 2F-85 in sim, 0.155 m; Franka Hand on the real robot). Uses its own MjData; never touches sim state.

## 7. Agent world state

Pieces, named for what they are:

### 7.1 Map (persistent)

Env-agnostic, no sim names, no parts, no geometry beyond rough locations. Contract between map building and the cooking agent. Parts (burners, handles) are **not** in the map; they're found by detection. On disk: `maps/<kitchen>/semantic_map.yaml`.

```yaml
frame: world
fixtures:
  stove:     { location: [3.4, 1.0], facing: [0.0, 1.0] }   # facing optional, toward open floor
  fridge:    { location: [0.6, 2.1], facing: [1.0, 0.0] }
  counter_1: { location: [2.0, 1.0], facing: [0.0, 1.0] }
  counter_2: { location: [2.0, 3.2], facing: [0.0, -1.0] }
objects:
  egg_carton: { location: [0.6, 2.1], in: fridge }
```

API: `get(name)`, `list()`, `labels()`, `in_range(pose, radius)`, plus `put(entry)` and `remove(name)`. A map entry's **label** is its name minus any `_n` suffix, with underscores read as spaces (`counter_2` → `counter`, `egg_cracker` → `egg cracker`).

Unlike v0.4, the map is no longer fixed during a run: it is the agent's record of where objects are. Picking an object removes it, placing puts it back (same name) where it was put, and an object seen somewhere new moves there (or joins the map). `chefbot/agent/world/kitchen.py` keeps the agent's belief beside it (door and burner states, where each object is and why it thinks so), shown each turn as the KITCHEN block. Both are built from the agent's own records only, never from ground truth.

### 7.2 Detections (scratch buffer)

The results of the latest `detect` call, in the world frame. Each entry: `id`, `label`, `position_world`, `confidence`, `seen_from` (base pose), `timestamp`, optional `map_name` (§7.3), `near_point_world`, `state`, `in_gripper`.

- **Overwritten on every `detect`** (still the v0.1 simplification).
- IDs: requested-class detections get `label_n` (`burner_1`, `pan_1`), numbered by distance. Detections matched to a map entry take the map entry's name (`stove`, `counter_2`, `mug`).
- `align`'s refine step updates only its target entry. A successful pick removes the held object's entry.

### 7.3 Nearby (view, never stored)

What the agent sees via `nearby()`. Built from the map, the detections, and the **current** pose:

- **Visible (alignable):** detections within `nearby_radius` of the current pose, including detected map entries.
- **Nearby, not visible:** map entries within `nearby_radius` that the last `detect` did not find, for whatever reason (behind the robot, occluded, missed). Not alignable; `go_to` first. A map object looked for at its spot and not seen twice is treated as missing and dropped from this list.
- **Holding:** the held object, on its own line (MANIP_SPEC §7.2).
- Sorted by distance; **distances are not shown** to the agent. Range handling belongs to `align`/`go_to`.
- Re-filtered against the current pose on every call, so items drop off as the robot drives away. Visible / not-visible status is from the last `detect`; if the robot turns afterward, the agent calls `detect` again.

**Map matching:** during `detect`, each map entry in range is queried by its label. Closest (detection, map entry) pairs are matched first, one to one, within `map_match_radius`. Unmatched detections of **fixture** labels are dropped (they're the map's to report); unmatched detections of objects keep a fresh `label_n` id, since loose objects move. Sim: trivial via ground truth. Real: use the map label as the detector prompt.

## 8. Agent tools

All return `ToolResult(success, error, message, data)`; poses in degrees in `data`. Motion tools take `wait: bool = True`; with `wait=False` they return immediately with `status: "moving"`. Under the plan loop, a blocking wait can also wake early on an event (a timer), returning `moving` with the events.

### `go_to(place: str, wait=True)`
1. Look up `place` in the map (a fixture or an object) → else `unknown_place` (message lists known places).
2. Goal = `location + approach_distance · facing` (an object without `facing` uses its holder's; with neither, the direction from `location` toward the current base pose), yaw facing `location`. For an object, the robot stands in front of the object itself, not the middle of its counter, and the message says where the agent believes it is.
3. `robot.go_to_pose(goal)`; if `wait`, `robot.wait()`.
- Errors: `unknown_place`, `no_path`, `blocked`, `not_localized`, `timeout`, `stopped`.

### `detect(classes: list[str] | None = None)`
1. `classes` defaults to `default_vocab` (agent.yaml) plus the labels of the map's objects. A map name works as a class (`egg_cracker` → `egg cracker`).
2. Query = `classes` ∪ labels of map entries within `nearby_radius`.
3. `detector.detect(query)` → match map entries (§7.3) → overwrite detections → update the map and the kitchen belief (§7.1).
4. **Return only results for the requested `classes`** (ids + labels, sorted by distance, no distances). Map entries are checked silently and appear only in `nearby()`.
- Nothing found for the requested classes → `success` with an empty list and a message saying so. If the map has an asked-for object close by but out of view, the message says to `go_to` it.

### `nearby()`
- Returns the nearby view (§7.3): visible items with ids, then nearby-not-visible map entries, then what is held. Does not run detection.

### `align(id: str, wait=True)`
1. Look up `id` in the nearby view.
   - Not present → `unknown_id`; message includes the current nearby list (or says to call `detect` if empty).
   - Nearby but not visible → `not_visible`; message: `go_to("<id>") first`.
2. Distance guard (backstop): xy distance base→item > `max_align_distance` → `too_far`, message: use `go_to` first.
3. `robot.align_to_point(target)` (the item's `near_point_world` if it has one, else its position); if `wait`, `robot.wait()`.
4. On success: re-detect the item's label; take the nearest detection within `refine_radius` of the stored position and update that entry only. If none found, still `success` with `data.refined = false`.
- Errors: `unknown_id`, `not_visible`, `too_far`, `unreachable`, `no_path`, `blocked`, `timeout`, `stopped`.

### `wait(timeout_s: float | None = None)`
- Waits for the current motion to end (or until timeout → `status: "moving"`). Returns the motion's result as a ToolResult. No motion → `idle`.

### `get_status()`
- Non-blocking motion status.

### `stop()`
- `robot.stop()`: halts the base and the arm. Valid anytime, including during motion started with `wait=False`.

### `get_pose()`
- Current base pose (degrees). Never fails.

## 9. Tool registry

`chefbot/agent/tools/registry.py`: OpenAI-style function-calling schemas + `dispatch(name, args) -> ToolResult`. `ToolRegistry(robot, detector, world_map, config, ...)`; it never knows which env it's using.

Where the tools now live:
- The tools that move the robot are robot-api-v1 skills, one folder each: `chefbot/skills/go_to/robotapi_v1/`, `chefbot/skills/align/robotapi_v1/` (and the manipulation ones). Each `skill.yaml` holds the description the LLM reads, its args and the capabilities it `needs`; its `main.py` calls the tool method in `agent/tools/nav.py` or `manip.py`.
- The tools that do not move it are yaml files under `chefbot/tools/` (`perception/detect.yaml`, `nearby.yaml`, `get_pose.yaml`, `holding.yaml`; `motion/wait.yaml`, `get_status.yaml`, `stop.yaml`; plus the plan and time tools), each naming its handler (`entry: nav.detect`).
- A tool is offered only when the robot has every capability it needs (`RobotAPI.capabilities()`) and the agent's `agent.yaml` lists it (`skills:` pins each skill to one version, `tools:` lists the rest; `chefbot/agents/session.py`).

Descriptions are written for an LLM and state the workflow: **`go_to` a fixture → `detect` what you need → `nearby` to see everything around you → `align` a visible id**; `align` only works on visible items from `nearby()`, and `stop` works mid-motion when motion was started with `wait=False`.

## 10. Config

- `chefbot/agents/<name>/agent.yaml` (one per agent; the default is `chefbot/agents/kitchen_planner/agent.yaml`), its `settings:` section: `approach_distance`, `nearby_radius`, `max_align_distance`, `map_match_radius`, `refine_radius`, `default_vocab`. The same file names the agent's harness, skills, tools, prompts and loop models (AGENT_SPEC.md).
- `chefbot/config/robot.yaml` (sim robot): footprint radius, safety margin, arm mount transform, `hardware: {arm, gripper}` (the arm and gripper described in `chefbot/embodiments/arms/<arm>.yaml` and `chefbot/embodiments/grippers/<gripper>.yaml`, which hold the joint limits, postures and `tcp`), control rate, gains, velocity/accel limits, pos/yaw tolerances, lookahead, deviation threshold, timeouts, `snap_radius`, `escape_collision_m`, `reach_clearance`, `top_down_max_height`, standoff rings, IK tolerances. `robot_real.yaml`, `robot_tidybot_fr3.yaml` and `robot_franka_hand.yaml` extend it (`extends: robot.yaml`, merged key by key).
- `chefbot/config/envs/robocasa.yaml`: task, robot, gripper, layout/style, control freq, physics timestep, shoulder camera, camera size, grid build settings, spawned objects, `maps_dir`, server host/port.
- The real robot: `chefbot/environments/real/config.yaml` (the onboard server's URL, link timing, cameras) and `chefbot/onboard/config.yaml` (on the robot computer).

## 11. Map building (env-side)

Every map is one folder under `maps/` with the same files whatever built it (`maps/README.md`).

- `chefbot/environments/robocasa/build_map.py`: from a RoboCasa scene, (a) project collision geoms in a height band (`grid.height_band`, 0.05 to 1.8 m) onto the floor → `grid.npy` + `grid.yaml` + `heights.npy` (robot layer), and (b) write fixture/object rough locations and facing → `semantic_map.yaml` (agent). Output: `maps/robocasa_layoutNNN_styleNNN/`. The RoboCasa ↔ ChefBot name table is shared with `GroundTruthDetector`. `serve.py` builds a missing map on start.
- `chefbot/environments/real/build_map.py`: the real kitchen from a hand-written `maps/<name>/spec.yaml` in the mocap frame (e.g. `maps/src_kitchen/`), adding `places.yaml` (named base poses). A map may also carry `heading_zones.yaml` and `marked.yaml` (places marked on the robot).

Note: the `robocasa_*` maps' `heights.npy` mark every obstacle as a wall until they are rebuilt with the RoboCasa builder (`maps/README.md`).

## 12. Acceptance criteria

**Boundaries** (`chefbot/tests/test_boundaries.py`):
- No module under `agent/`, `robot/`, `interface/` or `grasping/` imports robosuite, robocasa, isaaclab, isaacsim, omni, or `chefbot.environments`; `mujoco`/`mink` only under `robot/kinematics/` and in `robot/arm/ik.py`.
- `agent/` imports nothing from `chefbot.robot` (agent knows only RobotAPI), nor the proposers, fixtures, `Grasp`, `Placement` or `EnvState` (MANIP_SPEC §10). `interface/` imports neither the agent nor the robot layer; `robot/` does not import the agent.
- Envs don't import `chefbot.robot` or `chefbot.agent`, except the composition roots `environments/robocasa/serve.py` and `environments/real/check.py`. Envs and embodiments don't import `chefbot.runtime` or `chefbot.skills`.
- Agent definitions (`agents/`) and tool definitions (`tools/`) import no sim, robot layer, runtime or embodiments.
- `onboard/` runs on the interface alone (no robot layer, agent, envs, grasping, sims or kinematics), and nothing imports `chefbot.onboard`.
- `interface/skill_api.py` uses only the standard library and numpy.
- Only the loop harnesses and the step checker talk to an LLM; ground truth (the Observer) never reaches the agent's context.
- Nothing imports the skill labs (they live in agentic-skills-exploration).
- Agent suite passes without robosuite, robocasa, mujoco or mink installed; robot, transport and grasping suites pass without robosuite/robocasa.

**Robot layer** (FakeEnv: kinematic integrator; optional fake obstacle sets `base_in_contact`; `chefbot/tests/robot/`):
- Grid round trip; inflation correct. A* solves a maze; `NoPath` when enclosed; shortcut path collision-free. Footprint space and heading plans.
- Controller reaches goals within tolerance and respects limits; `blocked` on contact; `timeout`; velocity zero on every exit. Base guard and speed cap.
- `stop` during motion → `stopped` within one control tick; new motion preempts old.
- `wait()` returns on completion; `wait(timeout)` returns `moving` early.
- Goal snapping works; `align_to_point` returns `unreachable` for a target surrounded by obstacles.
- Reachability: point in front of arm reachable; 2 m away not.

**Transport:** every message type round-trips through the codec; `stop` works over `RemoteRobot` while a remote `wait()` is in progress.

**Agent** (FakeRobot + FakeDetector; `chefbot/tests/agent/`):
- Each tool's error paths, including: `unknown_id` message lists the nearby view; `not_visible` for undetected map entries; `too_far` backstop.
- `detect` returns only requested classes, while matched map entries appear as visible in `nearby()` and unmatched in-range map entries as not visible.
- Map matching assigns detections to the nearest map entry within `map_match_radius`.
- `nearby()` drops items as FakeRobot's pose moves away; `detect` overwrites detections; `align` refinement updates only its entry.

**Integration** (RoboCasa layouts 1 and 2; run in-process **and** over `RemoteRobot`; `chefbot/tests/environments/robocasa/`, marked `robocasa`):
- `go_to` every fixture from 3 random free starts.
- `go_to("stove") → detect(["burner"]) → nearby() → align(<a burner id>)`; same for fridge handle and microwave handle. Final reach verified by IK.
- Standing at the stove facing it, a map entry behind the robot shows as nearby-not-visible, and `align` on it returns `not_visible`.
- `go_to("fridge", wait=False) → stop()` halts the base.
- `chefbot/scripts/demo_nav.py` runs `go_to("stove") → detect(["burner", "pan"]) → nearby() → align("burner_1") → go_to("fridge") → detect(["fridge handle"]) → align("fridge handle_1")` and prints each ToolResult, with both `--env robocasa` and `--remote`.
- No base collisions with non-floor geoms.

## 13. Future work

Done since v0.4:
- **Real backend:** `chefbot/environments/real/` (RealEnv, a client of the onboard server in `chefbot/onboard/`), mocap localization, real kitchen maps, footprint-aware planning for TidyBot++ + FR3.
- **Idle time:** sim time still only advances while the robot layer calls `wait_for_next_tick`, but run time now advances while idle: the RoboCasa clock skips idle time without stepping physics and the cook model catches up (`chefbot/environments/robocasa/kitchen_state.py`, `chefbot/interface/clock.py`).
- **Map updates from doing:** objects move on the map after picks, places and detections (§7.1). Verified base poses are not written back.
- **Gripper model:** Menagerie's Robotiq 2F-85 in sim, replacing `tcp_offset` (MANIP_SPEC §3).

Still open (not built):
- **Stable detection IDs** across `detect` calls (associate by label + position) instead of overwriting. Removes the risk of the agent reusing an old ID that now points at a different object.
- **Part/fixture aggregation** (burner_1 belongs to stove) without precomputing parts in the map. (Today a handle is tied to the nearest fixture of its label only to record door states.)
- **Visibility refresh** when the robot turns after `detect` (currently the agent re-calls `detect`).
- **Re-detecting the right object** in `align`'s refine step, e.g. pass a crop / appearance features from the original detection instead of label + nearest position.
- **Annotated detection image** returned to the LLM (set-of-marks style IDs drawn on the frame).
- **Verified poses written back to the map** after successful aligns (learning-from-doing, à la MessyMem).
- An open-vocab `Detector` behind the agent's tools (and so the RobotAPI tool set on the real robot), VLM-generated default vocabulary, an Isaac backend, dynamic obstacles, `go_to_point` (VLM map pointing).

## 14. Open questions (answered)

- **RoboCasa base action space:** holonomic, velocity actuators, with heavy joint friction cancelled by a feedforward in `RoboCasaEnv`.
- **Shoulder camera:** RoboCasa's `robot0_frontview` (0.5 m behind the base center, 1.65 m up), set as `shoulder_camera` in `chefbot/config/envs/robocasa.yaml`. The real robot's mast camera is the `pole` camera.
- **Kitchen layouts for tests:** layouts 1 (a single wall of counters) and 2 (a wall plus an island).
- **Transport:** websocket + msgpack-numpy, used for both the agent hop and the onboard hop. The Isaac backend has not been started.
