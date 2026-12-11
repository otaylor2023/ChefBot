# ChefBot Manipulation Tools: Implementation Spec (v0.1, updated to the code)

> Updated 28 Nov 2026 from the root `MANIP_SPEC.md` (last changed 13 Oct 2026 by Olivia) to match the code; see the original for the first design.
> Sections that are still plans are marked "(not built)". Paths are relative to the repo root unless they start with `chefbot/`.

Builds on NAV_SPEC.md (the updated copy is `docs_updated/NAV_SPEC.md`). Same three layers (agent / robot / env), same rules: the agent decides, the robot plans and controls, the env actuates. Read NAV_SPEC §2 first.

## 1. Goal

Give the cooking agent real arm-based manipulation before any VLA exists:
- **Pick and place loose objects** with the real arm and gripper (classical primitives).
- **Open and close fixtures** (fridge, microwave, cabinets, drawers) and **turn burners and appliances on and off** via **scripted** sim calls for now, behind the same tool interface a real implementation will use later.
- **Use what is held** (built beyond v0.1): pour from a pan or bowl, lower a spoon or spatula into a pan, stir, lift it out.

The only things faked in sim are **perception inputs** (where the object is, which grasp to use) and the fixtures' motion. Arm motion, IK, and gripper control are real and env-agnostic, so they carry over to other backends.

Design reference: VoLo (NVIDIA, 2026) `grasp`/`place` primitives (segmentation → grasp proposal → IK → execute). Our sim versions replace the learned perception models with ground truth, because VoLo found GroundingDINO/SAM/Molmo fail on MuJoCo renders.

On the real robot (TidyBot++, FR3, Franka Hand) the RobotAPI manipulation path below is not used yet: there are no real proposers or fixture actuator. Real picks and places are chefbot-v1 skills instead (e.g. `chefbot/skills/kitchen_use/run1_v155_fr3/`, `chefbot/skills/place_in/v1/`), sandboxed programs written in the skill labs (agentic-skills-exploration) against `chefbot/interface/skill_api.py` and run by `chefbot/runtime/`.

## 2. Scope

**Built (v0.1 and after)**
- Robotiq 2F-85 gripper on the sim robot (replacing the Panda hand); the Franka Hand as an option.
- Arm control: joint-space and straight-line Cartesian moves, IK, contact-aware abort, and checks against a depth-camera world model with OMPL planning when the straight move is blocked.
- `pick_up(id)`, `place(id)`, `open(id)`, `close(id)`, `turn_on(id)`, `turn_off(id)`, `holding()` agent tools, plus held-object state; `pour`, `lower_into`, `lift_out`, `stir` for held tools.
- Ground-truth `GraspProposer` and `PlacementProposer` for RoboCasa.
- RoboCasa kitchens with spawned graspable objects.

**Still out** (see §13): real door/drawer opening with the arm, learned grasp proposals behind the RobotAPI, VLA tools behind the RobotAPI, placing inside shelves, squeezed or powered gadgets on the sim robot (`squeeze`/`release` exist as tools; `Robot` does not offer them).

## 3. Gripper change

- RoboCasa's mobile robot accepts robosuite's `Robotiq85Gripper`, but that model is not usable: its fingers jam on their own linkage at a gap of about 6 cm and go unstable on repeated closes. The sim uses MuJoCo Menagerie's 2F-85 instead, ported as a robosuite gripper (`chefbot/environments/robocasa/gripper.py`, `chefbot/environments/robocasa/assets/robotiq_2f85/`): real 4-bar linkage, 85 mm stroke, closes fully.
- `tcp_offset` is removed from NAV_SPEC's reachability: the TCP is the gripper's grip point (between the fingertip pads), `tcp` in `chefbot/embodiments/grippers/robotiq_2f85.yaml` (0.155 m past the flange, turned -45 degrees about the approach axis, measured on the sim's grip site). Reachability and grasp IK both target this TCP frame.
- The gripper is config: `gripper:` in `chefbot/config/envs/robocasa.yaml` (`robotiq_2f85` or `franka_hand`) must match `hardware.gripper` in the robot config. `chefbot/config/robot_franka_hand.yaml` runs the sim robot as the real FR3 with the Franka Hand (`chefbot/embodiments/grippers/franka_hand.yaml`).

## 4. Interface changes

### 4.1 Env (low-level; additions to NAV_SPEC §5.3)

```python
class Env(ABC):
    # existing: get_state, set_base_velocity, set_base_target, get_camera_rgbd, wait_for_next_tick
    def set_arm_joint_targets(self, q: np.ndarray) -> None: ...         # one position target per arm joint (rad)
    def set_arm_pose_target(self, flange_pose: np.ndarray) -> bool: ... # an arm with its own Cartesian controller; False: not supported
    def set_gripper(self, closed: float) -> None: ...                    # closes at >= 0.5
    def gripper_move(self, width: float, speed: float) -> None: ...     # the Franka Hand's move (default: open / close)
    def gripper_grasp(self, speed: float, force: float) -> None: ...    # the Franka Hand's grasp (default: close)
```

`EnvState` gains: `arm_q` (7,), `arm_qd` (7,), `gripper_width` (m between the pads), `gripper_closed_cmd` (bool), `arm_in_contact` (bool: unexpected arm/gripper-body contact; finger contacts excluded), `ee_wrench` (optional, 6,), and `localization` (NAV_SPEC §5.3).

In RoboCasa, `arm_in_contact` comes from the MuJoCo contact list: arm links 2 to 7, the hand and the gripper body touching the world or the mobile base. Finger geoms never count, nor does an object touching both pads (the held object). `base_in_contact` is the mobile base only.

Envs still contain no ChefBot controllers: they apply the latest targets and step. (The real arm's driver has its own Cartesian controller; the robot layer still plans each line with its IK and sends the flange poses along it.)

### 4.2 Perception proposers (`chefbot/interface/proposers.py`)

Like `Detector`, these are provided by the env in sim and by real perception later. The robot layer receives them by injection; it never imports an env.

```python
class GraspProposer(ABC):
    def propose(self, target: Detection) -> list[Grasp]: ...
# Grasp: tcp_pose_world (4x4), pregrasp_offset (m, along approach axis), width_hint (m), score,
#        retreat (3,) | None (world displacement after closing; None: straight up by lift_height),
#        object_box (2, 3) | None (the object's world box, treated as the target, not an obstacle)

class PlacementProposer(ABC):
    def propose(self, surface: Detection, held: HeldObject) -> list[Placement]: ...
# Placement: tcp_pose_world (4x4) at release, preplace_offset (m, world z), score
```

`Grasp`, `Placement` and `HeldObject` live in `chefbot/interface/types.py`. `HeldObject`: `label`, `grasp_width`, `picked_from` (3,), `box_in_tcp` (8, 3) | None (where the object hangs from the gripper).

### 4.3 FixtureActuator (`chefbot/interface/fixtures.py`; scripted in sim)

```python
class FixtureActuator(ABC):
    def set_state(self, fixture: Detection, open: bool) -> ActuationResult: ...
    def get_state(self, fixture: Detection) -> str: ...        # "open" | "closed" | "unknown"
    def get_power(self, appliance: Detection) -> str: ...      # "on" | "off" | "unknown" (default unknown)
    def set_power(self, appliance: Detection, on: bool) -> ActuationResult: ...
    def swept_xy(self, fixture: Detection, open: bool) -> np.ndarray | None: ...  # floor points a door sweeps
# ActuationResult: success, scripted (bool), message, fixture (stable name), obstacle_xy (N, 2) | None
```

The RoboCasa implementation (`ScriptedFixtureActuator`) sets the door / drawer joints directly and turns burners through the stove's knob joints (`chefbot/environments/robocasa/appliances.py`). `scripted=True` always.

### 4.4 RobotAPI (additions to NAV_SPEC §5.1)

```python
class RobotAPI(ABC):
    # existing: capabilities, go_to_pose, align_to_point, wait, get_status, get_base_pose
    def stop(self) -> None: ...                         # replaces stop_base: halts base AND arm
    def pick(self, target: Detection) -> None: ...      # non-blocking
    def place(self, surface: Detection) -> None: ...    # non-blocking
    def actuate_fixture(self, fixture: Detection, open: bool) -> None: ...  # non-blocking
    def set_power(self, appliance: Detection, on: bool) -> None: ...        # non-blocking
    def use_tool(self, action: str, target: Detection | None = None, seconds: float | None = None) -> None: ...
    def get_held(self) -> HeldObject | None: ...
```

All motion calls share the single motion thread from NAV_SPEC §6.4: one active motion at a time, a new call preempts, `stop()` preempts anything, `wait()` / `get_status()` work for all of them.

`use_tool` actions: `lower_into`, `lift_out`, `stir`, `pour`, `squeeze`, `release`. `capabilities()` says which groups a robot offers (`grasp`, `articulate`, `appliances`, `handheld_tools`, `trigger_tools`, `pour`); the agent is offered a tool only if the robot has what it needs. `Robot` offers all but `trigger_tools`.

`MotionResult.status` gains: `grasp_failed`, `no_grasp`, `no_placement`, `not_holding`, `already_holding`, `collision`, `unsupported`, `failed`.

## 5. Robot layer additions (`chefbot/robot/`)

```
robot/
  arm/
    arm_controller.py     # joint-space interpolation + Cartesian line moves -> joint or flange-pose targets
    ik.py                 # whole-arm IK via mink on the arm's MJCF (shared with reachability)
    gripper.py            # open/close + grasp verification from gripper_width
  skills/
    common.py             # ArmStack, approach planning, ready
    pick.py
    place.py
    pour.py
    tool_use.py           # lower_into, stir, lift_out
  kinematics/
    collision.py          # arm as capsules + gripper boxes; octree world from depth images
  safety.py               # BaseGuard, base/arm interlocks
```

`actuate_fixture` and `set_power` live in `robot/robot.py` rather than in a skill file of their own (v0.1 planned `skills/actuate.py`): stepping out of a door's way needs the base planner.

### 5.1 ArmController
- **Joint moves:** interpolate from current `arm_q` to a goal `q` with joint velocity/accel limits (`robot.yaml` `arm:`); send targets each tick.
- **Cartesian line moves:** straight-line TCP path (position lerp + orientation slerp), sampled at `cart_step` (~1 cm), IK solved per sample seeded from the previous solution; abort with `unreachable` ("no_ik: ...") if any sample fails or a joint jump exceeds `max_joint_jump`. On an env with `set_arm_pose_target`, the flange poses along the line are sent instead and tracked in Cartesian space.
- Every tick checks `arm_in_contact` → abort with `collision` (unless the motion is a phase that expects contact, e.g. the final approach to a grasp), and falling more than `tracking_tolerance` behind the target → `collision`.
- A planned move whose path enters the robot's own body (an embodiment's `body:`: the pole, the camera clamp, the base plate; `chefbot/embodiments/constraints.py`) is refused before it starts. RoboCasa's PandaOmron has none.
- Named joint configs in `chefbot/embodiments/arms/<arm>.yaml` (`postures:`): `stow` (compact, for driving), `ready` (above-workspace, start/end of skills), `carry` (holding an object while driving; same as `stow` for now).

### 5.2 IK
- One IK module (`robot/arm/ik.py`) used by both reachability (NAV §6.5) and execution, so "reachable" and "executable" agree.
- Full 6-DoF target (position + orientation) for manipulation; reachability keeps a position-only fast path but `pick`/`place` re-check with full poses.
- Joint limits respected (the sim Panda's limits from `chefbot/embodiments/arms/panda.yaml`, the FR3's from `fr3.yaml`); prefer solutions near the seed; nullspace pull toward the posture.

### 5.3 Safety / interlocks (robot-enforced, not agent-dependent)
- **Base and arm never move at the same time.**
- **Before any base motion:** arm moves to `stow`, or to `carry` if holding something. `go_to`/`align` do this automatically. (With `tuck_arm=False`, used on the real robot, the base drives with the arm as it is, its footprint covering it, and the arm moving stops the drive.)
- **Before any arm skill:** base must be stopped (`blocked` otherwise).
- Contact abort as in §5.1. On abort: stop, open nothing, return `collision` with the current state. The agent decides what to do next.

### 5.4 `pick(target)` (`robot/skills/pick.py`)
1. If holding something → `already_holding`. Base moving → `blocked`.
2. `GraspProposer.propose(target)` → none → `no_grasp`.
3. Sort by score; keep the first grasp whose approach, grasp and lift all have IK solutions clear of the camera world model (§5.7), at full distances or, in a tight spot, at `shorter_offsets`. None → `unreachable` ("align to it first").
4. Execute: to `ready` → path to the pregrasp → open gripper → Cartesian line to grasp pose (contact-expected phase) → close gripper.
5. **Verify:** `gripper_width` > `min_holding_width` (fingers didn't close fully on nothing). Fail → open, back out the way in, `grasp_failed`.
6. Lift (the grasp's `retreat`, else up by `lift_height`) → back to `ready`. Re-verify width (object didn't slip). Fail → `grasp_failed`.
7. Set held object (with `box_in_tcp` from the grasp's `object_box`). Success.

### 5.5 `place(surface)` (`robot/skills/place.py`)
1. Not holding → `not_holding`.
2. `PlacementProposer.propose(surface, held)` → none → `no_placement`. Filter by IK and the world model (preplace + place + retreat) → none → `unreachable`.
3. Execute: `ready` → preplace (above) → Cartesian line down to place pose (contact-expected) → open gripper → Cartesian retreat up (no higher than the approach came from) → `ready`.
4. **Verify:** gripper fully open (`error` otherwise). Clear held object.

### 5.6 `actuate_fixture(fixture, open)` and `set_power`
1. The actuator does not know the fixture → `unsupported`. Already in the asked state → `success`.
2. Reachability check (position-only, `can_touch`) from the current base pose to the fixture's handle/position. Fail → `unreachable` with "align first".
3. If the door would swing through where the base stands (`swept_xy`), the base first steps out of its arc (planned and driven; `blocked` if there is no room). Otherwise the arm goes to `ready` (so it looks plausible in video).
4. `FixtureActuator.set_state(...)`; an open door is added to the planning grid (`obstacle_xy`) until it is closed.
5. Return success with `scripted=True` in the data.

`set_power` is the same without the door handling.

### 5.7 Arm motion against what the cameras see (built beyond v0.1)
Each `pick` / `place` fuses the depth images of the cameras in `robot.yaml` (`planning.cameras`) into an octree, less the robot itself, the base box and the object being picked or held (`robot/kinematics/collision.py`). Every arm move is checked against it (the arm as capsules, the gripper as boxes); moves to and from the approach pose go straight when that is clear and are planned with OMPL's RRT-Connect otherwise. Limits: space no camera saw counts as free; no self-collision checks. Without cameras (or without `coal` / `ompl`) moves go straight, unchecked.

## 6. Sim implementations (`chefbot/environments/robocasa/`)

```
chefbot/environments/robocasa/
  grasp_proposer.py       # GroundTruthGraspProposer
  placement_proposer.py   # GroundTruthPlacementProposer
  fixture_actuator.py     # ScriptedFixtureActuator
  appliances.py           # burners and their knob joints
  objects.py              # loose objects' ground-truth geometry, shared by the proposers
  handles.py              # finds a handle in an object's collision mesh
  spawn.py                # object spawner (§6.4)
  gripper.py              # the 2F-85 and Franka Hand sim grippers (§3)
chefbot/grasping/handle.py  # env-agnostic: where to hold a handle, given its points
```

### 6.1 GroundTruthGraspProposer
- Look up the sim body matching the detection (same name table as `GroundTruthDetector`); grasps come from its collision geometry as a point cloud.
- Candidates:
  - **Top-down:** over the middle, fingers across the narrowest horizontal side (fingertips `grasp.depth` below the top for tall objects).
  - **Front:** from the robot's side at mid-height, gripper angled down, backing straight out afterwards (under a shelf or a wall cabinet).
  - **Side** for tall objects (height > `grasp.side_min_height`): horizontal approach at mid-height, lifting straight up.
  - **Handle:** a thin part sticking out one end (a pan's handle), found by `handles.detect_handle` (the stand-in for a part segmentation model) and held where `chefbot/grasping/handle.py` says (4.5 cm out from the body, least leverage).
  - **Rim:** the wall of an open container (a bowl).
- Reject candidates whose required width exceeds the gripper's stroke.
- Score: prefer top-down, prefer approach directions facing the robot. What is around the object is left to the robot layer's checks (§5.7).
- The Panda cannot hold its gripper level at counter height (wrist limit), which is why front and side grasps are angled.

### 6.2 GroundTruthPlacementProposer
- Surface = a detected fixture top (counter, burner, stove) or an object with a flat top (pan, plate, cutting board).
- Sample candidate (x, y) on the surface's top within reach; reject points whose footprint (held object's box, padded) overlaps other objects; for a burner or pan target, use its center. For a big surface, start from the detection's `near_point_world` (the free flat spot nearest the robot).
- TCP pose = held object's current grasp offset applied so the object's bottom sits `place.clearance` above the surface; keep the current gripper yaw if feasible, else nearest feasible yaw.

### 6.3 ScriptedFixtureActuator
- Maps fixture/part IDs (`fridge`, `fridge handle_1`, `microwave`, `cabinet_3`, drawers) to RoboCasa fixture joints and sets them.
- Works for the fridge (and its freezer), microwave, dishwasher, oven door, hinge cabinets and drawers; burners on and off.

### 6.4 Scene with objects
- The plain Kitchen task spawns no objects; `spawn.py` adds a configured set (`objects:` in `chefbot/config/envs/robocasa.yaml`) on counters or in the fridge at reset, so the NAV test layouts are reused. Jobs (`chefbot/jobs/*.yaml`) set their own objects.
- Objects are in the detector's name table and the map's `objects` section (written by `build_map.py`).
- Start set: egg (in the fridge), mug, bowl (rim grasp), bottled water, pan (handle grasp), cutting board. The cutting board is a place target only (`pick_up` returns `no_grasp`). The Panda cannot hold its gripper level at counter height (wrist limit), which is why the egg sits on the fridge's upper shelf.
- MuJoCo's no-slip solver is on (`noslip_iterations`): without it a held mug creeps out of the fingers within seconds.

## 7. Agent changes

### 7.1 Tools

All follow NAV_SPEC conventions: `ToolResult`, `wait=True` default, `id`s must be **visible** in `nearby()`. The methods are in `chefbot/agent/tools/manip.py` (`ManipTools`, `KitchenTools`, `HandheldTools`); the robot-moving ones are exposed as robot-api-v1 skills (`chefbot/skills/<name>/robotapi_v1/`), `holding` as `chefbot/tools/perception/holding.yaml`.

No object/fixture typing: any visible id can be passed to any tool, and the agent decides what makes sense (pick an egg, open a fridge). Wrong-kind calls fail through the normal path with a clear message: `pick_up("counter_1")` → `no_grasp` ("no graspable object found for counter_1"); `open("egg_1")` → `unsupported` ("egg_1 is not an openable fixture").

- **`pick_up(id, wait=True)`** (the method is `ManipTools.pick`): id must be visible. Errors: `unknown_id`, `not_visible`, `already_holding`, `no_grasp`, `unreachable` ("align to it first"), `grasp_failed`, `collision`, `stopped`, `timeout`.
- **`place(id, wait=True)`**: `id` is the surface/target (counter_1, burner_2, pan_1). Errors: `unknown_id`, `not_visible`, `not_holding`, `no_placement`, `unreachable`, `collision`, `stopped`, `timeout`.
- **`open(id, wait=True)` / `close(id, wait=True)`**: fixture or handle id. Result includes `"scripted": true`. Errors: `unknown_id`, `not_visible`, `unreachable`, `unsupported`, `blocked`.
- **`turn_on(id)` / `turn_off(id)`**: a burner or appliance; scripted like doors.
- **`pour(id)`, `lower_into(id)`, `lift_out()`, `stir(seconds)`** for what is held; `squeeze()` / `release()` where the robot offers them.
- **`holding()`**: returns the held object id/label or nothing.
- **`stop()`**: unchanged name; stops base and arm.

`pick_up`/`place`/`open` do **not** auto-align. If unreachable, they fail and the agent calls `align`: one way to do things, visible in the trace. (`open`/`close` may still move the base a step to clear a door's arc, §5.6.)

### 7.2 Held object

- On successful `pick_up`, the agent records `held = {id, label}`, removes that id from detections, and takes the object off the map.
- `nearby()` shows the held object in its own line: `Holding: egg_1`.
- On successful `place`, `held` is cleared and the object goes back on the map (same name) where it was put; it reappears in the next `detect`.
- **The held object is excluded from detection** while held (GroundTruthDetector skips the grasped body), so it never shows up as a new visible id. Things seen inside it (the egg in a held cracker) come back with `in_gripper` and keep their names.
- On `grasp_failed` mid-carry (slip), `held` is cleared and the message says the object may have dropped.

### 7.3 Registry descriptions

The workflow description (`chefbot/agent/tools/registry.py`): **`go_to` → `detect` → `align` → `pick_up` → `go_to` → `detect` → `align` → `place`**. The `open`/`close` skill descriptions say they are scripted and require being aligned to the fixture or its handle.

## 8. Config

`chefbot/config/robot.yaml`: `arm:` (joint velocity/accel limits, Cartesian speed and accel, `cart_step`, `max_joint_jump`, joint and tracking tolerances, settle time, Cartesian tolerances), `skills:` (`lift_height`, `retreat_height`, timeout), `planning:` (cameras, voxel, self-filter margin, base box, timeout, `shorter_offsets`), `ik:` tolerances, `hardware: {arm, gripper}`. Named joint configs (`stow`, `ready`, `carry`) and joint limits are in `chefbot/embodiments/arms/<arm>.yaml`; `tcp`, gripper open width, `min_holding_width`, settle times in `chefbot/embodiments/grippers/<gripper>.yaml`.

`chefbot/config/envs/robocasa.yaml`: `gripper`, `noslip_iterations`, `arm.kp`, object spawn set (`objects:`, `spawn:`), `grasp:` (`depth`, `side_min_height`, `pregrasp_offset`), `place:` (`clearance`, `preplace_offset`). Supported fixture types are in code (`fixture_actuator.py`), not config.

## 9. Repo layout additions

```
chefbot/
  interface/
    proposers.py          # GraspProposer, PlacementProposer
    fixtures.py           # FixtureActuator; Grasp, Placement, HeldObject, ActuationResult are in types.py
  robot/
    arm/ ...              # §5
    skills/ ...
    kinematics/collision.py
    safety.py
  agent/tools/
    manip.py              # pick, place, open, close, turn_on/off, holding, handheld tools
  skills/<name>/robotapi_v1/  # pick_up, place, open, close, turn_on, turn_off, pour, lower_into, lift_out, stir, squeeze, release
  tools/perception/holding.yaml
  grasping/handle.py
  embodiments/arms/, embodiments/grippers/
  environments/robocasa/
    grasp_proposer.py, placement_proposer.py, fixture_actuator.py, appliances.py
    objects.py, handles.py, gripper.py, assets/robotiq_2f85/
    spawn.py              # object spawner (§6.4)
  scripts/
    demo_manip.py
```

## 10. Boundary rules (additions to NAV_SPEC §12)

- `robot/` imports proposers and actuators only via `interface/`; never `chefbot.environments`.
- `agent/` never sees grasp poses, joint configs, or TCP frames, only ids and results: it may not import `Grasp`, `Placement`, `EnvState`, `interface/proposers.py` or `interface/fixtures.py` (`chefbot/tests/test_boundaries.py`).
- Proposers and actuators are env-side and may use sim ground truth; nothing else may.
- `chefbot/grasping/` (shared grasp geometry) depends only on the interface: no agent, robot layer, sim, `mujoco` or `mink`.
- `mujoco`/`mink` in the robot layer only under `robot/kinematics/` and in `robot/arm/ik.py`.

## 11. Acceptance criteria

**Robot layer** (FakeEnv extended with an arm integrator, gripper width, and a fake graspable object; `chefbot/tests/robot/`):
- Joint moves reach targets within tolerance and respect limits; Cartesian line moves track a straight line.
- IK: reachable pose solved; unreachable pose rejected; solutions within joint limits.
- `arm_in_contact` mid-move → `collision`, arm stops within one tick.
- Interlock: calling `go_to_pose` while holding moves the arm to `carry` first; arm skills refuse while the base is moving.
- `pick` on a fake object → success, `get_held()` set; on "nothing there" → `grasp_failed` and gripper reopened.
- `stop()` during a pick halts the arm.
- Collision model and world checks (`test_collision.py`); moves into the robot's body refused (`test_arm_body.py`).

**Agent** (FakeRobot; `chefbot/tests/agent/test_manip_tools.py`): error paths for every tool; held-object bookkeeping; `nearby()` shows `Holding:`.

**Integration** (RoboCasa layouts 1 and 2, in-process and over `RemoteRobot`; `chefbot/tests/environments/robocasa/test_manip.py`):
- For each object in the start set placed on a counter: `go_to` → `detect` → `align` → `pick_up` succeeds in ≥ 4/5 trials (per-object rates printed with `-s`).
- `pick_up` without `align` from far away → `unreachable`.
- Wrong-kind calls fail through the normal path.
- Full carry: pick a mug from a counter → `go_to("stove")` (arm goes to `carry` automatically) → `detect` → `align` → `place(burner_1)`; mug ends within 5 cm of burner center.
- `open("fridge")` after aligning to the fridge handle → door open, result `scripted: true`; `close` reverses it. Scripted actuation for each fixture type.
- `chefbot/scripts/demo_manip.py` runs: `go_to("fridge") → detect(["fridge handle"]) → align → open → detect(["egg"]) → align → pick_up → close("fridge") → go_to(counter) → detect(["counter"]) → align → place` and saves a video + JSON trace like the nav demo.
- No unexpected arm collisions with fixtures during any successful run.

## 12. Open questions (answered)

1. **`Robotiq85Gripper`:** accepted, but unusable (jams near 6 cm, unstable linkage). Replaced by Menagerie's 2F-85 (§3); grip site 0.155 m past the flange, -45 degrees about the approach axis.
2. **`arm_in_contact`:** cheap from MuJoCo contacts; the geom pairs are in §4.1.
3. **Handles:** RoboCasa objects are single bodies with no handle sites, so handles are found from the collision mesh (`handles.py`) and held where `chefbot/grasping/handle.py` says. Bowls are held by the rim.
4. **Fixtures:** scripted open / close works for the fridge (and freezer), microwave, dishwasher, oven door, hinge cabinets and drawers.
5. **Panda vs FR3:** same kinematics (checked to 1e-15 m), different limits on joints 4 and 6. The sim's start pose is outside the FR3's limits, so the sim uses the Panda's (`chefbot/embodiments/arms/panda.yaml`) and the real robot the FR3's (`fr3.yaml`).

## 13. Future work

Done since v0.1:
- **Obstacle-aware arm motion** in part: the depth-camera octree and OMPL RRT-Connect (§5.7), not a full planner such as cuRobo.
- **Pouring and tool use** (`pour`, `lower_into`, `stir`, `lift_out`).
- **Force-limited gripping** on the interface: `Env.gripper_grasp(speed, force)` (the Franka Hand's grasp). The sim 2F-85 is still binary.
- **Learned and VLA-style skills** exist outside the RobotAPI path: chefbot-v1 skills from the labs (Gemini-calling `chefbot/skills/pick_up/gemini_v1/`, `kitchen_use`, `tongs_lift`) run sandboxed on the real robot.

Still open (not built):
- **Real door/drawer opening:** grasp the handle, then follow the hinge/slide trajectory under impedance control (hinge axis from sim now; from the map or estimation on the real robot). The first candidate for a VLA tool.
- **Real proposers and fixture actuator** behind the RobotAPI (SAM/GroundingDINO segmentation + GraspGen/AnyGrasp grasps; VLM/Molmo pointing for placement), so `pick_up`/`place`/`open` run on the real robot.
- **π0.5 as a tool** alongside the primitives, VoLo-style, for contact-rich steps (cracking, flipping).
- Placing inside shelves, tool grasps (spatula, tongs) on the sim robot, regrasps; the held object in the arm's collision model; self-collision checks.
- Grasp/place verification from the wrist camera rather than gripper width alone.
- Object/fixture typing in `nearby()` (`not_pickable` / `not_openable` errors) if traces show the agent misusing tools.
