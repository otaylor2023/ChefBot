import numpy as np
import pytest

from chefbot.skills.stove_controls.v1 import base_press


class Fixture:
    def __init__(self, fault=None, max_step=.000501):
        self.max_step = max_step
        self.x = 0.
        self.commands = []
        self.stopped = False
        self.fault = fault

    def proprio(self):
        flange = np.eye(4)
        flange[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        flange[0, 3] = self.x
        state = dict(flange_pose_odom=flange.tolist(), base_pose_odom=[self.x, 0., 0.],
                     ee_wrench_odom=[-200*self.x, 0., 0.], gripper_closed_cmd=True,
                     gripper_width_m=.013, state_age_s=.01, linear_step_limit_m=.1/15, angular_step_limit_rad=.625/15)
        if self.fault and self.x >= .002:
            state.update(self.fault)
        return state

    def act_base(self, rows):
        (target,) = rows
        assert self.x < target[0] <= min(.020, self.x+self.max_step)
        assert target[1:] == [0., 0.]
        self.x = target[0]
        self.commands.append(target)
        return {"proprio": self.proprio()}

    def halt_motion(self):
        self.stopped = True


@pytest.mark.parametrize("fault,reason", [
    (None, "wrist travel limit"),
    ({"ee_wrench_odom": [-50., 0., 0.]}, "force limit"),
    ({"ee_wrench_odom": [0., 20., 0.]}, "sideways force limit"),
    ({"ee_wrench_odom": None}, "invalid feedback"),
    ({"state_age_s": .2}, "stale feedback"),
    ({"gripper_closed_cmd": False}, "grip unconfirmed"),
])
def test_press_stops(fault, reason):
    fixture = Fixture(fault)
    result = base_press.run(fixture)
    assert result["reason"] == reason
    assert fixture.stopped and not result["knob_depression_confirmed"]
    assert fixture.x <= (.020 if fault is None else .00225)


def test_sandboxed_stage_halts_real_host_on_feedback_loss(tmp_path, monkeypatch):
    from chefbot import embodiments, skills
    from chefbot.runtime import models
    from chefbot.runtime.episode import run_episode
    from chefbot.tests.onboard.test_real_host import host_on

    host, _ = host_on(embodiments.load("tidybot_fr3"), tmp_path)
    fixture = Fixture({"state_age_s": .3})
    original = host.proprio
    monkeypatch.setattr(host, "proprio", lambda: {**original(), **fixture.proprio()})

    def step(row, mode):
        assert mode == "base"
        fixture.act_base([row])
        return dict(pos_error_m=0., rot_error_rad=0., base_error_m=0., ik_ok=True)

    monkeypatch.setattr(host, "step", step)
    skill = skills.load("stove_controls/v1")
    try:
        result = run_episode(host, None, 0, skill.dir, tmp_path / "ep",
                             models.Ledger(tmp_path / "ledger.jsonl", 0.), None,
                             skill.access(), args={"stage": "base_press_held"}, record=False)
        assert result["returned"]["reason"] == "stale feedback", result
        assert host._stop and fixture.commands
    finally:
        host.close()


def test_single_increment_caps_total_command():
    fixture = Fixture()
    base_press.run(fixture, single_increment=True, increment_mm=.5)
    assert fixture.stopped
    assert max(row[0] for row in fixture.commands) == .0005


def test_five_mm_increment_sends_full_target():
    fixture = Fixture(max_step=.005)
    base_press.run(fixture, single_increment=True, increment_mm=5)
    assert fixture.commands == [[.005, 0., 0.]]
    assert fixture.stopped


def test_ten_mm_ramp_and_force_stop():
    free = Fixture()
    base_press.run(free, single_increment=True, increment_mm=10, force_limit_n=15)
    assert free.commands[-1][0] == .010 and free.stopped
    loaded = Fixture({"ee_wrench_odom": [-15., 0., 0.]})
    result = base_press.run(loaded, single_increment=True, increment_mm=10, force_limit_n=15)
    assert result["reason"] == "force limit" and loaded.stopped and loaded.x < .010


@pytest.mark.parametrize("bind,switch_test,hold_shift,stop_reason", [
    (False, False, (0., 0.), None),
    (True, False, (0., 0.), None),
    (False, True, (0., 0.), None),
    (False, True, (-.0091, 0.), "forward wrist travel fell below 5 mm during hold"),
    (False, False, (-.0083, 0.), "press depth lost at starting orientation"),
    (False, False, (-.026, 0.), "turn position drift"),
    (False, False, (-.002, .026), "turn position drift"),
])
def test_held_press_turn_and_return(monkeypatch, bind, switch_test, hold_shift, stop_reason):
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    monkeypatch.syspath_prepend(str(Path(base_press.__file__).parent))

    class TurnFixture(Fixture):
        angle = 0.
        holding = False

        def proprio(self):
            state = super().proprio()
            pose = np.asarray(state["flange_pose_odom"])
            pose[0, 3] = 4 * self.x  # Actual travel lags the combined 5:1 wrist/base command.
            if self.holding:
                pose[:2, 3] += hold_shift
            pose[:3, :3] = Rotation.from_rotvec([self.angle, 0, 0]).as_matrix() @ pose[:3, :3]
            state["flange_pose_odom"] = pose.tolist()
            state["ee_wrench_odom"] = [-min(self.x*40000, 43), 0, 0, 2.1 if bind and self.angle > .04 else 0, 0, 0]
            return state

        def act(self, rows):
            row, = rows
            if row[8] > self.x:
                assert np.allclose(row[:3], [5*row[8], 0, 0])
                self.last_approach_position = list(row[:3])
                self.x = row[8]
            else:
                self.holding = True
                assert np.allclose(row[8:], [self.x, 0, 0])
                assert np.allclose(row[:3], self.last_approach_position)
            r = Rotation.from_quat([*row[4:7], row[3]])
            initial = Rotation.from_matrix([[0,0,1],[1,0,0],[0,1,0]])
            self.angle = (r * initial.inv()).as_rotvec()[0]
            if stop_reason == "press depth lost at starting orientation":
                self.angle = 0.  # Lost depth before the wrist followed the turn command.
            return {"proprio": self.proprio(), "steps": [{"ik_ok": True}]}

    fixture = TurnFixture()
    result = base_press.run(fixture, single_increment=True, increment_mm=20, turn_return=True, switch_test=switch_test)
    assert fixture.stopped
    assert .005 <= result["press_at_turn"]["wrist_m"] < .0052
    assert 0 < result["press_at_turn"]["arm_extension_m"] < .005
    assert result["press_at_turn"]["inward_n"] >= 40
    if stop_reason:
        assert result["reason"] == stop_reason
        if switch_test:
            assert not result["rotation_started"]
        return
    if switch_test:
        assert result["reason"] == "zero-angle hold complete"
        assert result["last_commanded_angle_deg"] == 0 and not result["rotation_started"]
        return
    assert result["rotation_started"]
    if bind:
        assert result["reason"] == "spindle torque change reached 2 Nm"
    else:
        assert result["reason"] == "return orientation reached"
        assert 29.5 <= result["max_angle_deg"] <= 30.01 and abs(result["last_angle_deg"]) < .7


@pytest.mark.parametrize("travel_scale,inward_n", [(1., 42.), (2., 39.)])
def test_one_threshold_alone_does_not_trigger_turn(monkeypatch, travel_scale, inward_n):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(base_press.__file__).parent))

    class RigidArm(Fixture):
        def act(self, rows):
            row, = rows
            self.x = row[8]
            state = self.proprio()
            state["flange_pose_odom"][0][3] *= travel_scale
            state["ee_wrench_odom"] = [-inward_n, 0., 0., 0., 0., 0.]
            return {"proprio": state, "steps": [{"ik_ok": True}]}

    robot = RigidArm()
    result = base_press.run(robot, single_increment=True, turn_return=True)
    assert robot.stopped and result["press_at_turn"] is None
    assert (result["wrist_advance_m"] >= .005) == (inward_n < 40)
    assert not result["rotation_started"]


@pytest.mark.parametrize("stiffness, expected", [(10000., "return orientation reached"),
                                                  (4000., "return orientation reached"),
                                                  (2000., "increment elapsed")])
def test_axial_force_hold(monkeypatch, stiffness, expected):
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    monkeypatch.syspath_prepend(str(Path(base_press.__file__).parent))

    class Spring(Fixture):
        depth = 0.
        rotation = Rotation.identity()
        pressure_loss_m = 0.
        restored_outward = False
        restored_return = False

        def proprio(self):
            state = super().proprio()
            flange = np.asarray(state["flange_pose_odom"])
            flange[0, 3] = self.depth
            flange[:3, :3] = self.rotation.as_matrix() @ flange[:3, :3]
            state["flange_pose_odom"] = flange.tolist()
            state["ee_wrench_odom"] = [-stiffness*self.depth, 0, 0, 0, 0, 0]
            return state

        def act(self, rows):
            row, = rows
            initial = Rotation.from_matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
            next_rot = Rotation.from_quat([*row[4:7], row[3]]) * initial.inv()
            if (next_rot*self.rotation.inv()).magnitude() > 1e-6:
                assert abs(self.depth*stiffness - 60) <= 3
            change = (next_rot*self.rotation.inv()).as_rotvec()[0]
            # The handle yields during both legs. Depth and load must recover
            # while the angle is held, using the existing axial command.
            if stiffness == 10000. and next_rot.as_rotvec()[0] > .1:
                if change > 1e-6 and not self.restored_outward:
                    self.pressure_loss_m += .0012
                    self.restored_outward = True
                elif change < -1e-6 and not self.restored_return:
                    self.pressure_loss_m += .0007
                    self.restored_return = True
            if self.commands:
                assert abs(row[0] - self.commands[-1][0]) <= .000120001
            self.commands.append(row)
            commanded_extension = row[0] - self.x
            self.depth, self.x, self.rotation = row[0]-self.pressure_loss_m, row[8], next_rot
            assert self.x == pytest.approx(.25 * commanded_extension)
            return {"proprio": self.proprio(), "steps": [{"ik_ok": True}]}

    robot = Spring()
    result = base_press.run(robot, single_increment=True, turn_return=True, hold_force_n=60, force_limit_n=70)
    if stiffness == 10000.:
        assert robot.restored_outward and robot.restored_return
    assert robot.stopped and result["reason"] == expected
    assert 0 < result["press_command_m"] <= .020
    assert result["rotation_started"] == (expected == "return orientation reached")


def test_force_hold_respects_existing_stop():
    with pytest.raises(ValueError, match="below the force limit"):
        base_press.run(Fixture(), turn_return=True, hold_force_n=60, force_limit_n=50)


@pytest.mark.parametrize("stage, overrides, target", [
    ("press_turn_return", {}, 50),
    ("press_turn_return", {"hold_force_n": 0}, 0),
    ("press_switch_test", {}, 0),
])
def test_turn_stage_hold_defaults(monkeypatch, stage, overrides, target):
    import importlib.util
    from pathlib import Path
    directory = Path(base_press.__file__).parent
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("stove_entry", directory / "main.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    import base_press as sandbox_press
    monkeypatch.setattr(sandbox_press, "run", lambda robot, **options: options)
    options = entry.run(None, stage=stage, **overrides)
    assert options["fixed_press"] is True
    assert options["hold_force_n"] == target
    assert options["force_limit_n"] == 50


def test_turn_press_target_and_travel_stop(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(base_press.__file__).parent))

    class WristFeedback(Fixture):
        def act(self, rows):
            row, = rows
            self.commands.append(row)
            state = self.proprio()
            # Emulate overshoot after the controller has reached its commanded target.
            at_target = sum(command[0] >= .020 for command in self.commands)
            state["flange_pose_odom"][0][3] = (.040 if at_target >= 3 else
                                                .0399 if at_target == 2 else row[0])
            return {"proprio": state, "steps": [{"ik_ok": True}]}

    robot = WristFeedback()
    result = base_press.run(robot, single_increment=True, increment_mm=20, turn_return=True)
    assert robot.stopped and result["reason"] == "wrist travel limit"
    assert result["wrist_advance_m"] == .040
    assert max(row[0] for row in robot.commands) == .020


def test_force_press_limits_pending_approach_without_rebasing_on_contact(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(base_press.__file__).parent))

    class LaggedContact(Fixture):
        def act(self, rows):
            row, = rows
            self.commands.append(row)
            state = self.proprio()
            if len(self.commands) == 42:
                # A single contact reading must not cause a jump to the measured position.
                state["flange_pose_odom"][0][3] = .005
                state["base_pose_odom"][0] = .00026
                state["ee_wrench_odom"] = [-41., 0., 0., 0., 0., 0.]
            elif len(self.commands) == 43:
                state["state_age_s"] = 1.
            return {"proprio": state, "steps": [{"ik_ok": True}]}

    robot = LaggedContact()
    result = base_press.run(robot, single_increment=True, turn_return=True, hold_force_n=60, force_limit_n=70)
    assert result["reason"] == "stale feedback"
    assert .002 < robot.commands[-2][0] <= .008
    assert robot.commands[-1][0] - .00026 == pytest.approx(robot.commands[-2][0] + .8*.00012)
    assert robot.commands[-1][8] == pytest.approx(result["base_press_command_m"])


@pytest.mark.parametrize("base_lag,arm_extension", [(0., .0008), (.00095, .00005), (.0015, -.00047)])
def test_tracking_base_assists_compliant_arm(monkeypatch, base_lag, arm_extension):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(base_press.__file__).parent))

    class CompliantArm(Fixture):
        def act(self, rows):
            row, = rows
            self.commands.append(row)
            if len(self.commands) > 40:
                # Even while allocating motion to the base, preserve an arm-extension goal.
                assert row[0] - self.x > .001
            self.x = max(0., row[8] - base_lag)
            state = self.proprio()
            # Measured wrist travel includes actual base motion and arm extension.
            depth = self.x + min(arm_extension, row[0] - self.x)
            state["flange_pose_odom"][0][3] = depth
            state["ee_wrench_odom"] = [-10000*depth, 0, 0, 0, 0, 0]
            return {"proprio": state, "steps": [{"ik_ok": True}]}

    robot = CompliantArm()
    result = base_press.run(robot, single_increment=True, turn_return=True, switch_test=True,
                            hold_force_n=60, force_limit_n=70)
    assert result["reason"] == "zero-angle hold complete"
    assert result["base_assist_m"] > .002
    assert result["press_at_turn"]["wrist_m"] >= .005
    assert result["peak_force_n"] < 70


def test_stalled_press_reports_tracking_before_timeout(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(base_press.__file__).parent))

    class Stationary(Fixture):
        def act(self, rows):
            self.commands.extend(rows)
            state = self.proprio()
            state.update(arm_q=[0.] * 7, arm_q_cmd=[.001] * 7)
            return {"proprio": state, "steps": [{"ik_ok": True}]}

    fixture = Stationary()
    result = base_press.run(fixture, single_increment=True, increment_mm=30, turn_return=True,
                            hold_force_n=60, force_limit_n=70)
    assert result["reason"] == "press stalled at arm and base tracking bounds"
    assert fixture.stopped and len(fixture.commands) < 180
    assert result["arm_extension_command_m"] == pytest.approx(.008)
    assert result["joint_tracking_at_stop"]["command_rad"] == [.001] * 7


@pytest.mark.parametrize("switch_test,base_fraction,angle_deg", [(True, .5, 30), (False, .5, 30), (False, 1., 30), (False, .5, 180), (False, .8, 180), (False, .5, -90), (False, .5, 270), (False, .5, -270)])
def test_independent_15mm_targets_held_through_rotation(monkeypatch, switch_test, base_fraction, angle_deg):
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    monkeypatch.syspath_prepend(str(Path(base_press.__file__).parent))

    class LoadedPress(Fixture):
        previous_angle = 0.
        saw_return = False

        def act(self, rows):
            row, = rows
            self.commands.append(row)
            offset = min(.015, len(self.commands)*.0002)
            # The base only reaches half its command. The arm goal is still
            # the complete offset from its starting pose in that measured base.
            assert row[8] == pytest.approx(offset)
            assert row[0] - self.x == pytest.approx(offset)
            self.x = row[8] * base_fraction
            state = self.proprio()
            flange = np.asarray(state["flange_pose_odom"])
            initial = Rotation.from_matrix(flange[:3, :3])
            orientation = Rotation.from_quat([*row[4:7], row[3]])
            angle = (orientation * initial.inv()).as_rotvec()[0]
            if angle_deg > 0 and not self.saw_return and self.previous_angle == 0 and angle > 1e-8:
                assert angle == pytest.approx(state["angular_step_limit_rad"])
            if abs(angle - self.previous_angle) > 1e-8:
                assert offset == .015
            self.saw_return |= angle < self.previous_angle - 1e-8
            self.previous_angle = angle
            if angle_deg == 180 and angle > np.deg2rad(179.5):
                orientation = Rotation.from_rotvec([np.deg2rad(180.2), 0., 0.]) * initial
            flange[:3, :3] = orientation.as_matrix()
            flange[0, 3] = self.x + .6*offset
            state["flange_pose_odom"] = flange.tolist()
            load = 35.7 if base_fraction == .8 else 55.1
            state["ee_wrench_odom"] = [-min(load, offset*5000), 0, 0, 0, 0, 0]
            return {"proprio": state, "steps": [{"ik_ok": True}]}

    robot = LoadedPress()
    result = base_press.run(robot, single_increment=True, turn_return=True, fixed_press=True,
                            switch_test=switch_test, hold_force_n=50, force_limit_n=65, turn_angle_deg=abs(angle_deg),
                            setting_delta=angle_deg if angle_deg < 0 or angle_deg > 180 else None)
    if angle_deg < 0 or angle_deg > 180:
        assert result["ok"] and result["last_angle_deg"] == pytest.approx(angle_deg, abs=.5)
        assert not robot.stopped
        return
    if angle_deg == 180:
        assert result["max_angle_deg"] == pytest.approx(180.2)
        assert abs(result["last_angle_deg"]) < .7
    assert result["reason"] == ("zero-angle hold complete" if switch_test else "return orientation reached")
    assert bool(robot.saw_return) == (not switch_test)
    assert result["arm_extension_command_m"] == result["base_press_command_m"] == .015
    assert result["combined_travel_goal_m"] == .020


@pytest.mark.parametrize("start,end,legs", [("OFF", "9", [270.]), ("9", "OFF", [-270.]),
                                           ("OFF", "5", [180.]), ("OFF", "9", [202.5, 67.5]),
                                           ("1", "W3", [-22.5]), ("W2", "W2", [])])
def test_remembered_settings_and_regrasps(monkeypatch, start, end, legs):
    from pathlib import Path
    from unittest.mock import Mock
    monkeypatch.syspath_prepend(str(Path(base_press.__file__).parent))
    import settings
    robot = Mock()
    robot.proprio.return_value = {"gripper_closed_cmd": False}
    robot.request_review.return_value = {"action": "approve"}
    monkeypatch.setattr(settings.K, "look", lambda *a, **kw: {"cameras": {"pole": {"depth": None}}})
    planned = iter(legs)
    def approach(robot, stage, *args, **kwargs):
        if stage == "pregrasp":
            assert kwargs["next_turn_deg"] == settings.degrees(end) - kwargs["dial_deg"]
            return {"ok": True, "planned_delta_deg": next(planned)}
        return {"ok": True}
    at = Mock(side_effect=approach)
    release = Mock(return_value={"ok": True})
    press = Mock(return_value={"ok": True})
    monkeypatch.setattr(settings, "press", press)
    monkeypatch.setattr(settings, "centered_handle", lambda robot, at_target, burner, obs, front: (obs, front))
    monkeypatch.setattr(settings, "landmarks", lambda *args: ({"cameras": {"pole": {"depth": None}}, "proprio": {"base_pose_odom": [0, 0, 0]}}, np.zeros(3)))
    monkeypatch.setattr(settings.K, "open_hand", lambda *args: {"gripper_width_m": .078})
    monkeypatch.setattr(settings.K, "drive_base", lambda *a, **kw: {"base_pose_odom": [0, 0, 0]})
    result = settings.set_level(robot, at, release, "front_right", start, end, 20, 50, None)
    assert result["ok"] and result["commanded_deg"] == settings.degrees(end)
    assert [call.kwargs["setting_delta"] for call in press.call_args_list] == legs
    assert all(call.kwargs["hold_force_n"] == 45 for call in press.call_args_list)
    assert release.call_count == len(legs)
    assert [call.kwargs["dial_deg"] for call in at.call_args_list[::2]] == [
        settings.degrees(start) + sum(legs[:i]) for i in range(len(legs))]


@pytest.mark.parametrize("delta,freeze", [(270., False), (-270., False), (270., True)])
def test_setting_waits_for_measured_progress(monkeypatch, delta, freeze):
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    monkeypatch.syspath_prepend(str(Path(base_press.__file__).parent))

    class LaggingWrist(Fixture):
        angle = 0.
        full_target_ticks = 0

        def act(self, rows):
            row, = rows
            self.commands.append(row)
            self.x = row[8] / 2
            state = self.proprio()
            pose = np.array(state["flange_pose_odom"])
            start = Rotation.from_matrix(pose[:3, :3])
            command = Rotation.from_quat([*row[4:7], row[3]])
            wrapped = np.degrees((command * start.inv()).as_rotvec()[0])
            requested = np.sign(delta) * ((np.sign(delta) * wrapped) % 360)
            if abs(requested - delta) < .01:
                self.full_target_ticks += 1
            if not freeze or abs(self.angle) < 160:
                self.angle += np.clip(requested - self.angle, -1.45, 1.45)
            pose[:3, :3] = (Rotation.from_euler("x", self.angle, degrees=True) * start).as_matrix()
            pose[0, 3] = self.x + .6 * row[8]
            state.update(flange_pose_odom=pose.tolist(), ee_wrench_odom=[-48., 0., 0., 0., 0., 0.])
            return {"proprio": state, "steps": [{"ik_ok": True}]}

    robot = LaggingWrist()
    result = base_press.run(robot, single_increment=True, fixed_press=True, turn_return=True,
                            setting_delta=delta, force_limit_n=70)
    if freeze:
        assert robot.stopped and result["reason"] == "setting turn stalled"
        assert robot.full_target_ticks == base_press.TURN_STALL_TICKS + 1
    else:
        assert result["ok"] and result["last_angle_deg"] == pytest.approx(delta, abs=.5)
        assert robot.full_target_ticks > base_press.TURN_STALL_TICKS


@pytest.mark.parametrize("decision", ["retry", "return", "pressure_recovers"])
def test_setting_pressure_review_preserves_grasp_and_turn_origin(monkeypatch, decision):
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    monkeypatch.syspath_prepend(str(Path(base_press.__file__).parent))

    class PressureDrop(Fixture):
        reviewed = False
        angle = 0.
        state = None

        def proprio(self):
            return self.state or super().proprio()

        def act(self, rows):
            row, = rows
            assert row[7] == 1
            self.commands.append(row)
            assert row[0] <= .033001 and row[8] <= .015001
            self.x = row[8]
            state = super().proprio()
            flange = np.array(state["flange_pose_odom"])
            start = Rotation.from_matrix(flange[:3, :3])
            rot = Rotation.from_quat([*row[4:7], row[3]])
            self.angle = np.degrees((rot * start.inv()).as_rotvec()[0])
            flange[:3, :3] = rot.as_matrix()
            flange[0, 3] = row[0] * .7
            force = 20. if self.angle >= 15. and not self.reviewed else 42.
            if decision == "pressure_recovers" and self.angle >= 15.:
                force = min(59., 23. + 10500. * max(0., row[0] - .030))
            state.update(flange_pose_odom=flange.tolist(), ee_wrench_odom=[-force, 0., 0., 0., 0., 0.])
            self.state = state
            return {"proprio": state, "steps": [{"ik_ok": True}]}

        def request_review(self, question, actions, cameras):
            assert not self.reviewed and 15 <= self.angle < 20
            assert actions == ["retry", "return"] and set(cameras) == {"wrist", "pole"}
            assert decision != "pressure_recovers"
            np.testing.assert_allclose(self.commands[-1][:3], self.commands[-2][:3])
            assert self.commands[-1][8] == self.commands[-2][8] == .015
            assert self.commands[-1][0] > .032
            self.reviewed = True
            return {"action": decision}

    robot = PressureDrop()
    result = base_press.run(robot, single_increment=True, fixed_press=True, turn_return=True,
                            setting_delta=60., force_limit_n=70, hold_force_n=50)
    assert robot.reviewed == (decision != "pressure_recovers")
    assert max(row[0] for row in robot.commands) > .031
    if decision == "return":
        assert robot.stopped and result["reason"] == "axial force did not settle"
    else:
        assert result["ok"] and result["last_angle_deg"] == pytest.approx(60., abs=.5)
