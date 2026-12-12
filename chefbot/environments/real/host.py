"""The real robot as an episode host: what runtime/episode.py drives in place of a simulator, so a lab skill
(interface chefbot-v1) runs on the robot unchanged.

The robot software is the robot layer's (chefbot/host/layer.py RobotLayer), the same in every simulator: the
whole-body controller (IK every tick, joint targets to the arm), the speed profile, the command guard (SafetyStop:
joint limits, the keep-out of the robot's own parts, plate clearance, the flange's floor over the plate, the floor;
chefbot/host/guard.py), the base's stops, the hold on a fault. This host adds what only the real robot has: real time
(a control thread runs the layer's control step after step toward the latest target, so the robot keeps holding its
last command while the skill thinks or waits on a model; robot time counts from the skill's first request), the link's
stalls (a late state is waited out, a lost one faults), the ready move, Enter before each move (confirm), and dry_run
(nothing sent to the arm or the gripper; the arm's joints taken to be where they were commanded, the cameras real).
The base moves only if the host is made with base=True (an arm-only skill never needs it).

Nothing measures the task on the real robot: measure() is empty and runs are unscored.

Evidence (docs/evidence.md): with an open episode's laptop folder (`evidence`, or $CHEFBOT_EVIDENCE_DIR) the host
writes into it every command the layer accepted (commands.jsonl), its events (events.jsonl: the run's start and end,
halts and SafetyStops, the link dropping and coming back) and each control step's pose (host.jsonl); the robot
computer records the cameras and the robot's state itself.

(agentic-skills-exploration's environments/real/host.py, on ChefBot's RealEnv and controller.)
"""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path

import numpy as np

from chefbot.embodiments import Robot, Speed
from chefbot.host.guard import FLANGE_Z_MIN, FLOOR_CLEAR_Z, OPEN_WIDTH, CommandGuard, SafetyStop  # noqa: F401  (their old home)
from chefbot.host.layer import ARM_FROZEN_S, RobotFault, RobotLayer  # noqa: F401
from chefbot.interface.types import Pose2D

from chefbot.interface.workspace import READY  # noqa: E402  (the ready position: one copy, the robot computer's too)
READY_SPEED = 0.3  # rad/s, the fastest joint, going home
# The robot's state can lag while a camera frame (~2 MB) crosses the link ahead of it: the control loop holds (sends
# nothing new; the arm holds its last target) while it is STATE_LATE_S..STATE_LOST_S old, and stops only past that.
STATE_LATE_S, STATE_LOST_S = 0.4, 3.0

GuardedEnv = CommandGuard  # its old name (chefbot/host/guard.py)


NAV_RADIUS_M = 0.37  # go_to_place's routes: the base's corner radius (its 0.56 x 0.48 m footprint round its centre)
WAYPOINT_TOL_M, WAYPOINT_TOL_DEG = 0.06, 12.0  # a route's waypoints are passed through loosely; the place exactly


class RealHost:
    realtime = True

    def __init__(self, robot: Robot, speed: Speed, out_dir: Path, record: bool = False, dry_run: bool = False,
                 confirm: bool = True, base="hold", url: str | None = None, flange_z_min: float = FLANGE_Z_MIN,
                 log=print, env=None, cameras=None, base_map=None, evidence=None, run: str | None = None):  # fmt: skip
        """env: the robot's Env (default: RealEnv from environments/real/config.yaml; tests give a fake).
        cameras: the skill's (its manifest's); the robot holds all its cameras open for the run (an older server: these;
        None: all of them).
        base: the robot layer's base mode (chefbot/host/layer.py BASE_MODES; True: mocap, False: hold). "mocap": the
        base is guarded by the robot layer's base stops (the embodiment's base_guard): never without live mocap, and
        with base_map (a map folder, maps/README.md), never into it and no faster than it can stop. "odometry": on
        wheel odometry alone (no mocap; no map), its speed held to interface/limits.py ODOMETRY_BASE_PROFILE.
        evidence: the open episode's laptop folder (default $CHEFBOT_EVIDENCE_DIR; none: nothing written); run: this
        run's id in it (default $CHEFBOT_RUN_ID, else out_dir's name)."""
        self.robot, self.out, self.record, self.log, self.setup = robot, Path(out_dir), record, log, None
        self.confirm, self.dry_run, self.n_moves = confirm, dry_run, 0
        kin = robot.kin
        mount = kin.root_in_world(Pose2D(0.0, 0.0, 0.0))  # the arm base on the base
        if env is None:
            from chefbot.environments.real.env import RealEnv

            # flange_to_control serves pose targets only, which the host never sends (GuardedEnv refuses them)
            held = base in ("hold", False)  # arm only: no base odometry needed (its driver may be down)
            env = RealEnv.from_config(np.eye(4), url=url, flange_in_base=lambda q: mount @ kin.flange_pose(q),
                                      require_base=not held)  # fmt: skip
        self.raw_env = env
        if hasattr(env, "max_state_age_s"):  # get_state fails only past STATE_LOST_S: shorter stalls are waited out
            env.max_state_age_s = max(env.max_state_age_s, STATE_LOST_S)
        keep = getattr(env, "keep_cameras_open", None)
        if keep is not None:
            keep(list(env.camera_mounts) if cameras is None else list(cameras))
        self.base_map = base_map  # go_to_place routes on its grid
        self.layer = RobotLayer(self.raw_env, robot, speed, base=base, base_map=base_map, flange_z_min=flange_z_min,
                                dry_run=dry_run, log=lambda m: log(m.replace("[robot]", "[real]")))  # fmt: skip
        self.env, self.ctl, self.hz = self.layer.env, self.layer.ctl, self.layer.hz
        self.cond = threading.Condition()
        self.step_count, self.frames, self.fault = 0, [], None
        self._thread, self._stop, self._clock_on, self._row, self._rec = None, False, False, None, None
        from chefbot.environments.real.evidence import EvidenceLog

        self.evidence = EvidenceLog.open(evidence, run or os.environ.get("CHEFBOT_RUN_ID") or self.out.name, log=log)
        self._stalled_at: float | None = None
        if dry_run:
            log("[real] dry run: nothing is sent to the arm or the gripper; the cameras are real")
        if self.layer.base_mode == "hold":
            log("[real] the base holds (arm only)")
        elif self.layer.base_mode == "odometry":
            log(f"[real] the base drives on wheel odometry alone (no mocap, no map), at most {speed.base_max_vel}")

    # -- episode -------------------------------------------------------------------

    def add_station_barriers(self, barriers):
        """Fixed-world vertical obstacles for a stationary base, transformed once at the live parking pose."""
        from chefbot.embodiments.constraints import VerticalBarrier

        loc = self.raw_env.localization()
        if self.layer.base_mode != "hold" or not loc.live:
            raise SafetyStop("station arm barriers require a held base and live mocap")
        pose = loc.mocap_pose
        c, s = np.cos(pose.yaw), np.sin(pose.yaw)
        body = self.env.body
        for spec in barriers:
            xy = np.array([spec["a"], spec["b"]]) - [pose.x, pose.y]
            a, b = xy @ np.array([[c, -s], [s, c]]) + body.base_xy
            self.robot.kin.constraints.append(VerticalBarrier(a, b, spec["radius"] + body.link_radius,
                                                              spec["name"]))
        self.env.constraints = self.robot.kin.constraints

    def go_ready(self, q_ready=READY, confirm: bool | None = None) -> None:
        """Before the episode: the arm to `q_home` along a straight line in joint space (its path clear of the
        keep-out, every step checked), Enter first (confirm, default the host's). A dry run doesn't move: it only says
        whether the arm is there (the cameras see the real arm)."""
        self.check_live()
        q0 = np.asarray(self.raw_env.get_state().arm_q, dtype=float)
        q1 = np.asarray(q_ready, dtype=float)
        far = float(np.abs(q1 - q0).max())
        if far < 0.02:
            return
        if self.dry_run:
            self.log(f"[real] dry run: the arm is {np.degrees(far):.0f} deg from the ready position and won't go there; the skill sees it where it is")
            return
        path = self._ready_path(q0, q1)
        if path is None:
            raise SafetyStop("no clear joint path to the ready position (around the pole's keep-out): move the arm nearer it first")
        if len(path) > 1:
            self.log(f"[real] ready: the straight way passes the keep-out; going around ({len(path) - 1} waypoint(s))")
        if self.confirm if confirm is None else confirm:
            input(f"\nReady: the arm to the ready position, {np.degrees(far):.0f} deg at most. Enter to move (Ctrl-C stops): ")
        tick = 0.05
        start = q0
        for w in path:
            n = max(1, int(math.ceil(float(np.abs(w - start).max()) / (READY_SPEED * tick))))
            k = 0
            while k < n:
                if self._state_late():  # the state stalled on the link: hold the last target, then go on
                    time.sleep(0.02)
                    continue
                k += 1
                self.env.set_arm_joint_targets(start + (w - start) * (k / n))
                self.raw_env.wait_for_next_tick(tick)
            start = w
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            if not self._state_late() and np.abs(np.asarray(self.raw_env.get_state().arm_q) - q1).max() <= 0.02:
                break
            self.raw_env.wait_for_next_tick(tick)
        err = float(np.abs(np.asarray(self.raw_env.get_state().arm_q) - q1).max())
        self.log(f"[real] ready ({np.degrees(err):.1f} deg off)")

    def start(self, task=None, seed: int = 0) -> Pose2D:
        """The robot starts where it is: odom is fixed here, and control begins."""
        return self.start_here()

    def start_here(self) -> Pose2D:
        if self._thread is not None and self._thread.is_alive():  # an agent's next skill: one control thread, not two
            self._stop = True
            self._thread.join(timeout=2.0)
        self.layer.reset()
        self.step_count, self.frames, self.fault, self._stop, self._clock_on, self._row = 0, [], None, False, False, None
        self._hold = self.hold_row()
        self.out.mkdir(parents=True, exist_ok=True)
        if self.evidence is not None:
            self.evidence.event("run_start", out=str(self.out), gripper_command=self.env.gripper_command,
                                base_mode=self.layer.base_mode, dry_run=self.dry_run)  # fmt: skip
        self._thread = threading.Thread(target=self._control, name="real-host-control", daemon=True)
        self._thread.start()
        return self.env.get_state().base_pose

    def go_to_place(self, x: float, y: float, yaw_deg: float, speed_mps: float = 0.08, turn_rps: float = 0.25,
                    tol_m: float = 0.01, tol_deg: float = 1.0, passes: int = 6) -> Pose2D:
        """Before a skill: the base to a pose in the world (mocap's frame, a map's places), so a skill starts from the
        same place every time. With a map, routed around its fixtures: A* on its grid inflated by the base's corner
        radius (NAV_RADIUS_M, so any heading clears them; robot/nav/astar.py), each waypoint reached loosely and the
        place itself exactly (from beside a fixture, out to the nearest routable point first; to a place beside one,
        the last short leg straight in). No map or no route: SafetyStop, never a straight drive across. Each leg reads mocap and the base's odometry, turns its goal into odometry, and drives
        straight there, slowly, base only: the arm's joints held where they are (run_real puts them at ready first,
        unless --keep-arm). The map's base guard holds throughout (a footprint into a fixture stops the robot). The
        place: passes until within tol_m / tol_deg by mocap, each measured once the base has stopped (mocap still).
        Not there after `passes`: SafetyStop, so the skill never starts from somewhere else. Returns the base's final
        pose in the world."""
        if self.layer.base_mode != "mocap":
            raise SafetyStop("go_to_place needs the base in mocap mode (live mocap; a map for its guard)")
        goal = Pose2D(float(x), float(y), math.radians(float(yaw_deg)))
        self.start_here()
        hold = None
        for k, wp in enumerate(self._route(goal)):
            self.log(f"[real] go_to_place: waypoint {k + 1} ({wp.x:.2f}, {wp.y:.2f})")
            _, hold = self._go_straight(wp, hold, speed_mps, turn_rps, WAYPOINT_TOL_M, WAYPOINT_TOL_DEG, 3, "waypoint")
        m, hold = self._go_straight(goal, hold, speed_mps, turn_rps, tol_m, tol_deg, passes, "go_to_place")
        return m

    def _route(self, goal: Pose2D) -> list[Pose2D]:
        """The waypoints before `goal` (none: A*'s path is the straight line): A* on the base map's grid, inflated by
        NAV_RADIUS_M. Always routed (2026-12-09): no map, or no route, is a SafetyStop, never a straight drive."""
        if not self.base_map:
            raise SafetyStop("go_to_place: no map to route on (run_real --map)")
        from chefbot.robot.nav.astar import AStarPlanner, NoPath, with_yaw
        from chefbot.scripts.real_map import load

        try:
            grid, _ = load(Path(self.base_map))
            g = grid.inflate(NAV_RADIUS_M)
            m = self._still_pose(None)
        except SafetyStop:
            raise
        except Exception as e:  # noqa: BLE001
            raise SafetyStop(f"go_to_place: can't route ({type(e).__name__}: {e})") from e
        start, end = (m.x, m.y), (goal.x, goal.y)
        pre = []
        if not g.is_free(*start):  # parked by a fixture: out to the nearest free cell first
            c = g.nearest_free_cell(*start, 0.3)
            if c is None:
                raise SafetyStop("go_to_place: the base is too near a fixture to route from: step it clear first")
            start = g.cell_to_world(c)
            pre = [start]
        last = end
        if not g.is_free(*end):  # the place is by a fixture: route to the nearest free cell, then straight in
            c = g.nearest_free_cell(*end, 0.4)
            if c is None:
                raise SafetyStop("go_to_place: the place is too near a fixture to route to")
            last = g.cell_to_world(c)
        try:
            pts = AStarPlanner(g).plan_xy(start, last)
        except NoPath:
            raise SafetyStop("go_to_place: no route on the map from here to the place (step the base clear, or another "
                             "place first)") from None
        pts = pre + pts[1:] if pre else pts[1:]
        if last == end:
            pts = pts[:-1]
        poses = with_yaw([(m.x, m.y), *pts, end], m.yaw, goal.yaw)[1:-1]
        self.log(f"[real] go_to_place: route via {[(round(q.x, 2), round(q.y, 2)) for q in poses]}")
        return poses

    def _go_straight(self, goal: Pose2D, hold, speed_mps, turn_rps, tol_m, tol_deg, passes, label):
        """Straight to `goal` (the world's) in passes, each measured once the base is still. Returns (pose, hold)."""
        from chefbot.robot.localization import compose, inverse

        for k in range(passes):
            m = self._still_pose(hold)
            err = (math.hypot(goal.x - m.x, goal.y - m.y), math.degrees(abs((goal.yaw - m.yaw + math.pi) % (2 * math.pi) - math.pi)))
            self.log(f"[real] {label} pass {k + 1}: {err[0] * 100:.1f} cm, {err[1]:.1f} deg from the goal")
            if err[0] <= tol_m and err[1] <= tol_deg:
                return m, hold
            p = self.proprio()
            b = Pose2D(*p["base_pose_odom"])
            target = compose(compose(b, inverse(m)), goal)  # the goal, in the frame of base_pose_odom
            dyaw = (target.yaw - b.yaw + math.pi) % (2 * math.pi) - math.pi
            seconds = max(1.0, math.hypot(target.x - b.x, target.y - b.y) / speed_mps, abs(dyaw) / turn_rps)
            n = max(2, int(seconds * self.hz))
            for i in range(1, n + 1):
                t = i / n
                bt = Pose2D(b.x + t * (target.x - b.x), b.y + t * (target.y - b.y), b.yaw + t * dyaw)
                self.step([bt.x, bt.y, bt.yaw], mode="base")  # the arm's joints held: no IK, nothing to chase
            hold = [bt.x, bt.y, bt.yaw]
        m = self._still_pose(hold)
        err = (math.hypot(goal.x - m.x, goal.y - m.y),
               math.degrees(abs((goal.yaw - m.yaw + math.pi) % (2 * math.pi) - math.pi)))
        if err[0] <= tol_m and err[1] <= tol_deg:
            self.log(f"[real] {label}: there, {err[0] * 100:.1f} cm, {err[1]:.1f} deg")
            return m, hold
        raise SafetyStop(f"{label}: not there after {passes} passes ({err[0] * 100:.1f} cm, {err[1]:.1f} deg off): "
                         "the skill doesn't start (move the base nearer, or --no-start-at)")

    def _still_pose(self, hold, still_m: float = 0.002, still_deg: float = 0.3, window_s: float = 0.6, timeout_s: float = 30.0,
                    fresh_s: float = 0.5, still_mps: float = 0.01, still_radps: float = 0.01):
        """The base's mocap pose once it has stopped, holding `hold` (the last target row; None: nothing commanded yet):
        for window_s (and at least 1 s after a motion) mocap fresh (newer than fresh_s), moving less than still_m /
        still_deg, and the wheels' odometry speed under still_mps / still_radps. (A stale mocap pose looks still: the
        skill started while the base was still driving, 2026-11-18.) SafetyStop if that isn't seen in timeout_s.
        (2026-12-09: 10 s and 0.5 cm/s stopped the agent's go twice, the wheels reading 0.5-2.4 cm/s while holding the
        target: now 30 s, and 1 cm/s as real_nav's arrival uses; mocap's 2 mm stillness is unchanged.)"""
        t0 = time.monotonic()
        ref, t_ref, why = None, t0, "no reading yet"
        while True:
            if hold is not None:
                self.step(hold, mode="base")
            else:
                time.sleep(1.0 / self.hz)
            s = self.env.get_state()
            loc = s.localization
            m = loc.pose if loc is not None else None
            now = time.monotonic()
            v = np.asarray(s.base_velocity, dtype=float)
            moving = float(np.hypot(v[0], v[1])) > still_mps or abs(float(v[2])) > still_radps
            if m is None or loc.age_s > fresh_s:
                ref, t_ref, why = None, now, "mocap stale or lost"
            elif moving:
                ref, t_ref, why = m, now, f"the wheels still turning ({np.hypot(v[0], v[1]) * 100:.1f} cm/s)"
            elif ref is None or math.hypot(m.x - ref.x, m.y - ref.y) > still_m or \
                    math.degrees(abs((m.yaw - ref.yaw + math.pi) % (2 * math.pi) - math.pi)) > still_deg:
                ref, t_ref, why = m, now, "mocap still moving"
            elif now - t_ref >= window_s and now - t0 >= (1.0 if hold is not None else 0.0):
                return m
            if now - t0 > timeout_s:
                raise SafetyStop(f"go_to_place: the base didn't settle in {timeout_s:.0f} s ({why}): the skill doesn't start")

    def check_live(self) -> None:
        """SafetyStop if the arm driver isn't publishing (its last joints stay in Redis, frozen: commands go nowhere)."""
        self.layer.check_live()

    def _ready_path(self, q0, q1):
        """Joint waypoints home clear of the arm's constraints (embodiments/arm_solvers/route.py's joint_path, the
        guard's own check on every leg as well), or None."""
        if self.env.path_clear(q0, q1):
            return [q1]
        from chefbot.embodiments.arm_solvers.route import Router

        kin = self.robot.kin
        planner = Router(None, kin.ik, kin.constraints, kin.body.hand_m if kin.body is not None else 0.0)
        path = planner.joint_path(q0, q1)
        if path is None:
            return None
        legs, a = [], q0
        for w in path:
            if not self.env.path_clear(a, w):
                return None
            legs.append(np.asarray(w, dtype=float))
            a = w
        return legs

    def _state_late(self) -> bool:
        """The robot's state is STATE_LATE_S..STATE_LOST_S old (a stall on the link: wait); past that, raise."""
        late = getattr(self.raw_env, "state_age", None)
        if late is None or late() <= STATE_LATE_S:
            return False
        if late() > STATE_LOST_S:
            raise RuntimeError(f"no state from the robot for {late():.1f} s: lost the onboard server?")
        return True

    def _control(self) -> None:
        """The layer's control step, after step toward the latest target (holding where it started until there is one)."""
        late = getattr(self.raw_env, "state_age", None)
        while not self._stop:
            try:
                if late is not None and late() > STATE_LATE_S:
                    self._link("drop", late())
                    if late() > STATE_LOST_S:
                        raise RuntimeError(f"no state from the robot for {late():.1f} s: lost the onboard server?")
                    time.sleep(0.02)  # a frame on the link: hold, then go on
                    continue
                self._link("back", None)
                row, mode = self._row or (self._hold, "whole")
                rec = self.layer.control_step(row, mode)
            except Exception as e:  # noqa: BLE001  (a fault: the layer held the robot; or the link lost)
                if self.layer.fault is None:
                    self.layer.fault = e
                    self.log(f"[real] stopped: {type(e).__name__}: {e}; holding")
                    self.layer.hold()
                self.fault = self.layer.fault
                self._fault_event(self.fault)
                with self.cond:
                    self.cond.notify_all()
                return
            with self.cond:
                self.step_count += self._clock_on
                self._rec = rec
                self.cond.notify_all()
            if self.evidence is not None:
                self._host_row(row, mode)

    # -- evidence ------------------------------------------------------------------

    def _link(self, what: str, age: float | None) -> None:
        """The link's stalls, as events: a drop when the state goes late, back when it is fresh again."""
        if what == "drop" and self._stalled_at is None:
            self._stalled_at = time.monotonic()
            if self.evidence is not None:
                self.evidence.event("link_drop", state_age_s=round(age, 3))
        elif what == "back" and self._stalled_at is not None:
            stalled, self._stalled_at = time.monotonic() - self._stalled_at, None
            if self.evidence is not None:
                self.evidence.event("link_back", stalled_s=round(stalled, 3))

    def _fault_event(self, fault) -> None:
        if self.evidence is None:
            return
        chain, e = [], fault
        while e is not None and len(chain) < 5:
            chain.append(e)
            e = e.__cause__ or e.__context__
        kind = "safety_stop" if any(isinstance(x, SafetyStop) for x in chain) else "halt"
        self.evidence.event(kind, reason=f"{type(fault).__name__}: {fault}", step=self.step_count)

    def _host_row(self, row, mode: str) -> None:
        try:
            p = self.layer.proprio(self.step_count)
            odom = self.ctl.odom
            self.evidence.host_row({"step": self.step_count, "mode": mode, "target": [round(float(v), 5) for v in row],
                                    "flange_pose_odom": np.round(np.asarray(p["flange_pose_odom"]), 5).tolist(),
                                    "base_pose_odom": [round(float(v), 5) for v in p["base_pose_odom"]],
                                    "arm_q_cmd": None if p["arm_q_cmd"] is None else [round(v, 5) for v in p["arm_q_cmd"]],
                                    "layer_gripper_command": p["gripper_command"],
                                    "odom_in_driver": [round(float(odom[0, 3]), 5), round(float(odom[1, 3]), 5),
                                                       round(math.atan2(odom[1, 0], odom[0, 0]), 5)]})  # fmt: skip
        except Exception as e:  # noqa: BLE001  (evidence never stops the robot)
            self.log(f"[real] evidence: host row: {type(e).__name__}: {e}")

    def step(self, row, mode: str = "whole") -> dict:
        """Make `row` the target and return after the next control step."""
        if self.fault is not None:
            self._note_row(row, mode, f"halted: {self.fault}")
            raise RobotFault(f"robot halted: {self.fault}")
        self._clock_on = True
        with self.cond:
            self._row = ([float(v) for v in row], mode)
            n = self.step_count
            if not self.cond.wait_for(lambda: self.step_count > n or self.fault is not None, timeout=3.0):
                self._note_row(row, mode, "halted: control loop stalled")
                raise RuntimeError("control loop stalled")
        if self.fault is not None:
            self._note_row(row, mode, f"halted: {self.fault}")
            raise RobotFault(f"robot halted: {self.fault}")
        self._note_row(row, mode, "ok")
        return self._rec

    def _note_row(self, row, mode: str, result: str) -> None:
        if self.evidence is not None:
            self.evidence.row_command(row, mode, result)

    def confirm_move(self, rows, mode: str = "whole") -> None:
        """Enter before the robot follows `rows`; robot time stops while waiting (the robot holds). Ctrl-C stops."""
        if not self.confirm:
            return
        p = self._proprio()
        F = np.array(p["flange_pose_odom"]) if mode == "whole" else self.robot.kin.flange_pose(p["arm_q"])
        if mode == "joints":  # as an arm move: where each row's joints put the flange (root frame), its gripper last
            rows = [[*self.robot.kin.flange_pose(np.asarray(r[:-1]))[:3, 3], 1.0, 0.0, 0.0, 0.0, r[-1]] for r in rows]
        if mode == "base":
            far, grip = 0.0, False
        else:
            far = max(np.linalg.norm(np.asarray(r[:3]) - F[:3, 3]) for r in rows)
            grip = (rows[-1][7] >= 0.5) != bool(p["gripper_closed_cmd"])
        if far < 0.02 and not grip and mode != "base":
            return  # a hold where it already is
        end = np.asarray(rows[-1], dtype=float)
        what = {"whole": "whole body", "arm": "arm only: the base holds", "joints": "arm joints: the base holds", "base": "base only: the arm holds"}[mode]
        parts = [] if mode == "base" else [f"the flange {np.round((end[:3] - F[:3, 3]) * 100, 1).tolist()} cm"
                                           f" ({'odom' if mode == 'whole' else 'arm base frame'}), farthest {far * 100:.1f} cm,"
                                           f" gripper {'closed' if end[7] >= 0.5 else 'open'}"]  # fmt: skip
        self.n_moves += 1
        clock, self._clock_on = self._clock_on, False
        try:
            input(f"\nMove {self.n_moves} ({what}): {len(rows)} steps ({len(rows) / self.hz:.1f} s). {'; '.join(parts)}."
                  f"{' [dry run]' if self.dry_run else ''}\nEnter to move (Ctrl-C stops): ")  # fmt: skip
        finally:
            self._clock_on = clock

    def _hold_now(self) -> None:
        self.layer.hold()

    def halt(self) -> None:
        if self.evidence is not None:
            self.evidence.command("hold", {}, "ok")
        self._stop = True
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._hold_now()

    def close(self) -> None:
        self.halt()
        if self.evidence is not None:
            self.evidence.event("run_end", steps=self.step_count, fault=None if self.fault is None else str(self.fault))
            self.evidence.close()
        self.raw_env.close()

    # -- what the skill sees -------------------------------------------------------------

    def gripper_move(self, width: float, speed: float) -> None:
        self._gripper("gripper_move", {"width": float(width), "speed": float(speed)}, lambda: self.layer.gripper_move(width, speed))

    def gripper_grasp(self, speed: float, force: float) -> None:
        self._gripper("gripper_grasp", {"speed": float(speed), "force": float(force)}, lambda: self.layer.gripper_grasp(speed, force))

    def _gripper(self, op: str, payload: dict, send) -> None:
        try:
            send()
        except Exception as e:
            if self.evidence is not None:
                self.evidence.command(op, payload, f"error: {type(e).__name__}: {e}")
            raise
        if self.evidence is not None:
            self.evidence.command(op, payload, "ok")

    def proprio(self) -> dict:
        self._clock_on = True  # the skill's first request starts robot time
        return self._proprio()

    def _proprio(self) -> dict:
        state = self.layer.proprio(self.step_count)
        if hasattr(self.raw_env, "state_age"):
            state["state_age_s"] = self.raw_env.state_age()
        return state

    def hold_row(self) -> list[float]:
        return self.layer.hold_row()

    def rgbd(self, names=None) -> dict[str, dict]:
        """The cameras' frames (`names`, or all), each one's pose in odom and in the root frame from its calibration
        (the pole's tracked, the wrist's through the arm's measured joints: where the camera really was, also in a dry
        run)."""
        self._clock_on = True
        inv = np.linalg.inv(self.ctl.odom)
        out = {}
        for name in self.raw_env.camera_mounts:
            if names is not None and name not in names:
                continue
            frame = getattr(self.raw_env, "camera_frame", None)
            if frame is not None:  # posed on the robot's state at the frame's capture: the base pose then
                r, base = frame(name)
            else:
                r = self.raw_env.get_camera_rgbd(name)
                base = self.raw_env.get_state().base_pose  # the pose it placed the camera by
            out[name] = {"rgb": r.rgb, "depth": r.depth, "K": np.asarray(r.intrinsics), "D": None, "model": "pinhole",
                         "cam_to_odom": inv @ r.cam_to_world, "cam_to_root": self.layer.cam_to_root(r.cam_to_world, base)}  # fmt: skip
        return out

    # -- what only the harness sees ------------------------------------------------

    def measure(self) -> dict:
        return {}  # nothing measures the task on the real robot

    def debug(self) -> dict:
        return {}

    def save_video(self, name: str = "video.mp4") -> Path | None:
        return None  # not recorded (the cameras' frames are the skill's; images it saves are in images/)
