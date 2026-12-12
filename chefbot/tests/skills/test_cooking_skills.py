"""The cooking skills (shrimp pasta demo) on the fake robot (tests/skills/cooking_fake.py): each runs end to end, and
what it does lands where it should: the button pressed at its height, the cup's lip over the pan's centre while it
pours and the cup back where it stood, the spoon's tip circling inside the pan near its floor and the spoon back in
its rest, the sieve's basket turned over above the pan and back in the pot. Plus: every skill's cookkit.py is the
original's copy."""

import numpy as np
import pytest

from chefbot.skills import ROOT
from chefbot.skills._cooking.sync import USERS
from chefbot.tests.skills.cooking_fake import FakeRobot
from chefbot.tests.skills.cooking_run import load_skill, run

PAN = np.array([0.62, -0.12])
PAN_R, PAN_FLOOR = 0.14, 0.46 + 0.06 / 8
POT = np.array([0.50, -0.36])  # the pot, its sieve's handle pointing right (-y), as on the real stove


@pytest.mark.parametrize("skill", USERS)
def test_each_skill_has_the_kit_as_it_is(skill):
    assert (ROOT / skill / "cookkit.py").read_text() == (ROOT / "_cooking" / "cookkit.py").read_text(), \
        f"{skill}/cookkit.py differs: python -m chefbot.skills._cooking.sync"


def shape(r, name):
    return next(s for s in r.shapes if s.name == name)


def test_press_button():
    out, r = run("press_button/v1", button="power button")
    assert out["ok"], out
    assert abs(out["presses"][0]["tip_z"] - 0.462) < 0.005  # the button's top
    assert np.linalg.norm(np.array(out["point"][:2]) - [0.80, 0.10]) < 0.01


def test_grasp_pour_and_put_the_cup_back():
    r = FakeRobot()
    g, _ = run("grasp_cup/v1", r, cup="cup")
    assert g["ok"], g
    c = g["cup"]
    n0 = len(r.path)
    for variant in ("liquid", "sticky"):
        out, _ = run("pour/cup_v1", r, target="pan", variant=variant, cup_radius_m=c["radius"], cup_height_m=c["height"],
                     grasp_below_top_m=c["grasp_below_top_m"])
        assert out["ok"], out
    tipped = []
    for F, P in r.path[n0:]:
        if P is None or P[2, 2] > np.cos(np.deg2rad(80)):
            continue
        rim = [(P @ np.r_[0.033 * np.cos(a), 0.033 * np.sin(a), 0.09, 1])[:3] for a in np.linspace(0, 2 * np.pi, 72)]
        lip = min(rim, key=lambda q: q[2])
        tipped.append((np.linalg.norm(lip[:2] - PAN), lip[2]))
    tipped = np.array(tipped)
    assert len(tipped) > 20
    assert tipped[:, 0].max() < 0.06  # the lip over the pan's centre
    assert tipped[:, 1].min() > 0.51  # and never down in it
    s, _ = run("set_down/v1", r, where="back", spot_forward_m=g["spot_forward_m"], spot_left_m=g["spot_left_m"],
               radius_m=c["radius"], grasp_above_bottom_m=c["grasp_above_bottom_m"])
    assert s["ok"], s
    cup = shape(r, "cup")
    assert np.linalg.norm(cup.T[:2, 3] - [0.50, 0.22]) < 0.01 and abs(cup.T[2, 3] - 0.46) < 0.005 and cup.T[2, 2] > 0.99


def test_stir_and_put_the_spoon_back():
    r = FakeRobot()
    handle = shape(r, "spoon handle")
    start = handle.T.copy()
    out, _ = run("stir/spoon_v1", r, spoon="wooden spoon", pan="pan", revolutions=2)
    assert out["ok"], out
    assert len(out["vertical_load_mean_n"]) == 2
    assert all(2.5 < load < 5.5 for load in out["vertical_load_mean_n"])
    bowl = shape(r, "spoon bowl")
    tips = []
    for F, P in r.path:
        if P is None:
            continue
        B = P @ bowl.T  # the bowl's pose while held
        tip = (B @ np.r_[-bowl.size[0], 0, 0, 1.0])[:3]
        tips.append(tip)
    tips = np.array(tips)
    low = tips[(tips[:, 2] < PAN_FLOOR + 0.03) & (np.linalg.norm(tips[:, :2] - PAN, axis=1) < 0.3)]  # stirring: near the pan's floor
    assert len(low) > 50
    assert np.linalg.norm(low[:, :2] - PAN, axis=1).max() < PAN_R - 0.02  # inside the pan, off its wall
    assert np.ptp(low[:, 0]) > 0.08 and np.ptp(low[:, 1]) > 0.08  # circles, not a poke
    assert np.linalg.norm(handle.T[:3, 3] - start[:3, 3]) < 0.01  # back in the rest
    assert r.width > 0.07  # and let go


@pytest.mark.parametrize("stage", ["all", "dump"])
def test_unverified_live_transfer_stops_before_motion(stage):
    result = load_skill("sieve_dump/v1").run(None, stage=stage)
    assert not result["ok"] and "whole-arm clearance" in result["reason"]


@pytest.mark.parametrize("feedback, expected", [
    ([("reached", .078), ("busy", .040), ("held", .016)], True),
    ([("reached", .078), ("empty", .002139)], True),
    ([("empty", .005)], True),
    ([("held", .0045)], True),
    ([("empty", .0051)], False),
    ([("empty", .078)], False),
    ([("refused", .002)], False),
    ([("reached", .078)] * 8, False),
    ([("held", .078)] * 8, False),
])
def test_sieve_waits_for_grasp_feedback(monkeypatch, feedback, expected):
    from unittest.mock import Mock

    skill = load_skill("sieve_dump/v1")
    robot = Mock()
    hold = Mock(side_effect=[
        {"gripper_closed_cmd": True, "gripper_width_m": width,
         "gripper_status": {"busy": result == "busy", "result": result}}
        for result, width in feedback
    ])
    monkeypatch.setattr(skill.K, "hold", hold)
    assert skill.grasp_handle(robot, 70)[0] is expected
    robot.gripper_grasp.assert_called_once_with(70, .05)
    assert hold.call_count == len(feedback)


@pytest.mark.parametrize("offset, aligned", [(0., True), (.08, False)])
def test_pole_depth_alignment_requires_basket_inside_pan(monkeypatch, offset, aligned):
    skill = load_skill("sieve_dump/v1")
    monkeypatch.setattr(skill.K, "look", lambda *args, **kwargs: {})
    angle = np.linspace(0., 2*np.pi, 80, endpoint=False)

    def finds(robot, query, *args, **kwargs):
        x, r, z = (0., .14, .46) if query == "frying pan" else (offset, .09, .68)
        points = np.column_stack([x + r*np.cos(angle), r*np.sin(angle), np.full_like(angle, z)])
        return [{"points": points, "top": z}]

    monkeypatch.setattr(skill.K, "find", finds)
    fallback = []
    monkeypatch.setattr(skill, "visible_outcome", lambda *args: fallback.append(True) or False)
    from unittest.mock import Mock
    assert skill.pan_aligned(Mock(), np.zeros(2), .46) == aligned
    assert not fallback


@pytest.mark.parametrize("second_finds_pan", [True, False])
def test_alignment_retries_missing_depth_before_visual_fallback(monkeypatch, second_finds_pan):
    from unittest.mock import Mock

    skill = load_skill("sieve_dump/v1")
    looks = Mock(side_effect=[{"frame": 1}, {"frame": 2}])
    monkeypatch.setattr(skill.K, "look", looks)
    def rim(robot, obs, name, xy, limits):
        if obs["frame"] == 1 or not second_finds_pan:
            return None
        return (xy, .14, .46) if name == "frying pan" else (xy, .09, .66)
    monkeypatch.setattr(skill, "observed_rim", rim)
    fallback = Mock(return_value=False)
    monkeypatch.setattr(skill, "visible_outcome", fallback)
    assert skill.pan_aligned(Mock(), np.zeros(2), .46) is (True if second_finds_pan else None)
    assert looks.call_count == 2
    assert fallback.call_count == int(not second_finds_pan)


def test_lag_recovery_never_commands_a_backward_step(monkeypatch):
    from unittest.mock import Mock

    skill = load_skill("sieve_dump/v1")
    robot = Mock()
    robot.proprio.return_value = {"arm_q": [0.] * 7, "gripper_width_m": .002}
    monkeypatch.setattr(skill.P, "segment", lambda *args: True)
    sent = []
    def track(rows):
        sent.extend(np.asarray(rows)[:, :7])
        robot.proprio.return_value["arm_q"] = rows[-1][:7]

    robot.act_joints.side_effect = track
    goal = np.array([0.] * 6 + [.16])
    previous = goal * .75
    assert skill.joint_waypoint(robot, goal, .46, last_command=previous)
    steps = np.diff(np.vstack([previous, *sent]), axis=0)[:, -1]
    assert steps.min() >= 0 and steps.max() <= skill.POUR_JOINT_STEP_RAD


@pytest.mark.parametrize("failure", [None, 0, 1])
def test_loaded_tip_rock_retraces_last_six_degrees(monkeypatch, failure):
    skill = load_skill("sieve_dump/v1")
    angles = np.arange(0., 102., 2.)
    tilt = [np.full(7, np.deg2rad(a)) for a in angles]
    legs = []

    def stream(robot, leg, rim_z, *, from_tip, at_tip, skip_short):
        assert from_tip and at_tip and not skip_short
        legs.append(np.rad2deg([q[0] for q in leg]))
        return len(legs) - 1 != failure

    monkeypatch.setattr(skill, "stream_path", stream)
    assert skill.rock_at_tip(None, tilt, angles, .46) == (failure is None)
    np.testing.assert_allclose(legs[0], [100., 98., 96., 94.])
    if failure == 0:
        assert len(legs) == 1
    else:
        np.testing.assert_allclose(legs[1], legs[0][::-1])


def test_pour_checks_links_at_measured_joints():
    skill = load_skill("sieve_dump/v1")
    measured = np.array([.1616, -.0079, -.1281, -1.1292, -.0052, 1.1040, -.7186])
    assert skill.P.clear(measured, .42)
    assert not skill.P.clear(measured, .78)
    assert skill.P.plan(measured, [skill.P.fr3.flange(measured)], .78) is None


@pytest.mark.parametrize("degrees", [90., 95., 100., 120.])
def test_pour_planner_matches_pole_guard_and_routes_around_contact(degrees):
    from chefbot.interface.workspace import BODY, arm_points

    skill = load_skill("sieve_dump/v1")
    contact = np.array([-.273152, -.761626, .0976791, -2.32406, -1.17223, 2.96079, .451319])
    assert not skill.P.clear(contact, .502)
    seed = np.array([.1174035, -.1824383, -.1281757, -1.4749487, -.0343219, 1.2583807, -.4330829])
    upright = skill.P.fr3.flange(seed)
    axis = skill.K.unit([-.332, -.943, 0.])
    _, tilt, angles = skill.planned_pour(seed, np.zeros(3), upright, upright, upright, axis, degrees, .502)
    assert angles[-1] == degrees
    for a, b in zip(tilt, tilt[1:]):
        for q in np.linspace(a, b, 15):
            host_clearances = BODY.clearance(arm_points(q, BODY.hand_m))[0]
            np.testing.assert_allclose(skill.P.pole_clearances(skill.P.fr3.frames(q)), host_clearances)
            assert host_clearances.min() > 0


def test_empty_trial_carry_warning_continues_to_pan_alignment_check(monkeypatch):
    skill = load_skill("sieve_dump/v1")
    robot = FakeRobot()
    robot.arm_only = False
    monkeypatch.setattr(skill, "visible_outcome", lambda robot, question: "receiving frying pan" not in question)
    monkeypatch.setattr(skill.P, "clear", lambda *args: True)
    monkeypatch.setattr(skill, "planned_pour", lambda seed, *args: ([seed], [], []))
    monkeypatch.setattr(skill.P, "segment", lambda *args: True)
    monkeypatch.setattr(skill, "cooktop_scan", lambda *args, **kwargs: object())
    monkeypatch.setattr(skill.P, "receding_carry_points", lambda *args: {})
    monkeypatch.setattr(skill.P, "nearest_observed", lambda *args: {"margin_m": -.01, "scan_odom_m": [.3, .1, .5]})
    monkeypatch.setattr(skill.P, "observed_path_clear", lambda *args: False)
    reviews = []
    def request_review(question, actions):
        reviews.append(actions)
        return {"action": "return"}
    robot.request_review = request_review
    result = skill.run(robot, stage="empty_trial", operator_confirmed_empty=True, drip_s=0)
    assert len(reviews) == 1 and "return" in reviews[0]
    assert not result["ok"]
    assert result["reason"] == "reviewer requested return; sieve released without pouring"
    assert robot.held is None and robot.width >= .07
    warnings = [line for line in robot.logs if line.startswith("carry clearance warning")]
    assert len(warnings) == 1
    assert all(field in warnings[0] for field in ("margin_m", "scan_odom_m", "carry_travel_m", "pixel"))


@pytest.mark.parametrize("shortfall", [0., .03])
def test_sieve_lift_uses_measured_height(monkeypatch, shortfall):
    skill = load_skill("sieve_dump/v1")
    robot = FakeRobot()
    robot.arm_only = False
    monkeypatch.setattr(skill, "visible_outcome", lambda *args: pytest.fail("unexpected visual lift check"))
    follow = skill.K.follow
    lifts = []

    def record_follow(robot, poses, grip):
        rise = poses[-1][2, 3] - skill.K.flange(robot)[2, 3]
        if rise > .003 and grip:
            lifts.append(rise)
            poses = [pose.copy() for pose in poses]
            for pose in poses:
                pose[2, 3] -= shortfall
        return follow(robot, poses, grip)

    monkeypatch.setattr(skill.K, "follow", record_follow)
    result = skill.run(robot, stage="lift", drip_s=1)
    assert result["ok"] == (shortfall == 0.), result
    assert lifts == pytest.approx([.16], abs=.003)
    assert robot.held is not None


def test_candidate_pour_keeps_wrist_height_and_handle_over_pan():
    skill = load_skill("sieve_dump/v1")
    start = skill.K.pose(skill.K.down_frame([1., 0., 0.]), [0.52, 0., 0.765])
    handle = np.array([0, 0, skill.HANDLE_AXIS_FROM_FLANGE_M, 1])
    for angle in np.deg2rad(np.arange(-90, 91, 5)):
        target = skill.pour_pose(start, [0., 1., 0.], angle)
        assert target[2, 3] == start[2, 3]
        assert (target @ handle)[:2] == pytest.approx((start @ handle)[:2])


@pytest.mark.parametrize("last_error, expected", [(.0249, True), (.025, False), (.0251, False)])
def test_pan_waypoint_reads_after_eighth_command(monkeypatch, last_error, expected):
    from unittest.mock import Mock

    skill = load_skill("sieve_dump/v1")
    robot = Mock()
    robot.proprio.side_effect = [
        {"arm_q": [error] * 7, "gripper_width_m": .002} for error in [.03] * 8 + [last_error]
    ]
    monkeypatch.setattr(skill.P, "segment", lambda *args: True)
    assert skill.joint_waypoint(robot, np.zeros(7), .42) == expected
    assert robot.act_joints.call_count == 8
    assert robot.proprio.call_count == 9


@pytest.mark.parametrize("offset, can_return", [(.029553, True), (.046, False)])
def test_return_from_short_pour_tip(monkeypatch, offset, can_return):
    from unittest.mock import Mock

    skill = load_skill("sieve_dump/v1")
    tip = np.zeros(7)
    measured = tip.copy()
    measured[-1] -= offset
    robot = Mock()
    state = {"arm_q": measured.tolist(), "gripper_width_m": .002}
    robot.proprio.return_value = state
    monkeypatch.setattr(skill.P, "segment", lambda *args: True)
    monkeypatch.setattr(skill.P, "clear", lambda *args: True)
    assert skill.joint_waypoint(robot, tip, .42, at_tip=True) == can_return
    assert robot.act_joints.call_count == (0 if can_return else 8)
    robot.act_joints.reset_mock()

    def track(rows):
        state["arm_q"] = rows[-1][:7]
        return {"proprio": state}

    robot.act_joints.side_effect = track
    upright = tip.copy()
    upright[-1] = -.1
    assert skill.stream_path(robot, [tip, upright], .42, from_tip=True) == can_return
    if can_return:
        first = robot.act_joints.call_args_list[0].args[0][0][-2]
        assert measured[-1] - .02501 <= first < measured[-1]
        np.testing.assert_allclose(state["arm_q"], upright)
    else:
        robot.act_joints.assert_not_called()


@pytest.mark.parametrize("recovers", [True, False])
def test_mid_pour_tracking_lag(monkeypatch, recovers):
    from unittest.mock import Mock

    skill = load_skill("sieve_dump/v1")
    robot = Mock()
    q = np.zeros(7)
    state = {"arm_q": q.tolist(), "gripper_width_m": .002}
    robot.proprio.return_value = state
    monkeypatch.setattr(skill.P, "clear", lambda *args: True)
    monkeypatch.setattr(skill.P, "segment", lambda *args: True)
    end = q.copy()
    end[-1] = 1.
    midway = end / 2
    sent = []

    def track(rows):
        target = np.array(rows[-1][:7])
        sent.append(target[-1])
        if len(sent) == 3:
            target[0] += .06  # transverse tracking error
            target[-1] -= .05
            state["arm_q"] = target.tolist()
        elif len(sent) < 3 or recovers or len(sent) > 11:
            state["arm_q"] = target.tolist()
        return {"proprio": state}

    robot.act_joints.side_effect = track
    assert skill.stream_path(robot, [q, midway, end], .42, at_tip=True)
    np.testing.assert_allclose(state["arm_q"], end)
    if not recovers:
        robot.log.assert_called_once()
        assert robot.log.call_args.args[0] == "skipping short pour target"
        # The eight settle batches expired. The next batch starts a rate-limited
        # segment from the lagging wrist and the skipped waypoint is passed.
        measured_at_timeout = sent[2] - .05
        assert measured_at_timeout < sent[11] <= measured_at_timeout + 8 * .02501
        assert max(sent[11:]) > midway[-1]


def test_intermediate_target_resumes_as_soon_as_it_recovers_tracking_tolerance(monkeypatch):
    from unittest.mock import Mock

    skill = load_skill("sieve_dump/v1")
    robot = Mock()
    state = {"arm_q": [0.] * 7, "gripper_width_m": .002}
    robot.proprio.return_value = state
    monkeypatch.setattr(skill.P, "segment", lambda *args: True)
    monkeypatch.setattr(skill.P, "clear", lambda *args: True)
    mid = np.array([0.] * 6 + [.1])
    end = mid * 2
    commands = []

    def track(rows):
        q = np.array(rows[-1][:7])
        commands.append(q.copy())
        if len(commands) == 1:
            q[0] += .06
        elif len(commands) == 2:
            q[0] += .028  # Inside the path tolerance, outside endpoint tolerance.
        state["arm_q"] = q.tolist()
        return {"proprio": state}

    robot.act_joints.side_effect = track
    assert skill.stream_path(robot, [np.zeros(7), mid, end], .42)
    assert commands[2][-1] > mid[-1]
    robot.log.assert_not_called()


def test_pour_streams_through_four_ticks_of_tracking_delay(monkeypatch):
    from unittest.mock import Mock

    skill = load_skill("sieve_dump/v1")
    robot = Mock()
    start = np.zeros(7)
    sent = [start.copy() for _ in range(5)]
    state = {"arm_q": start.tolist(), "gripper_width_m": .002}
    robot.proprio.return_value = state
    monkeypatch.setattr(skill.P, "segment", lambda *args: True)
    monkeypatch.setattr(skill.P, "clear", lambda *args: True)
    goals = np.linspace(start, np.array([0.] * 6 + [1.]), 6)

    def track(rows):
        sent.extend(np.array(row[:7]) for row in rows)
        state["arm_q"] = sent[-5].tolist()
        return {"proprio": state}

    robot.act_joints.side_effect = track
    assert skill.stream_path(robot, goals, .42)
    first_endpoint = next(i for i, q in enumerate(sent) if q[-1] == 1.)
    assert np.all(np.diff(np.asarray(sent[4:first_endpoint + 1])[:, -1]) > 0)


@pytest.mark.parametrize("track", [True, False])
def test_continuous_pour_from_measured_joints(track):
    skill = load_skill("sieve_dump/v1")
    seed = np.array([.1616, -.0079, -.1281, -1.1292, -.0052, 1.104, -.7186])
    start = skill.P.fr3.flange(seed)
    carry = start.copy()
    carry[2, 3] -= .05
    over = carry.copy()
    over[0, 3] += .086
    _, tilt, angles = skill.planned_pour(seed, [0., 0., 0.], start, carry, over, [-.017, -1., 0.], 90, .42)

    class JointRecorder:
        def __init__(self):
            self.q = tilt[0]
            self.sent = []
            self.logs = []

        def log(self, message, details):
            self.logs.append(message)

        def proprio(self):
            return {"arm_q": self.q.tolist(), "gripper_width_m": .002}

        def act_joints(self, rows):
            self.sent.extend(np.array(rows)[:, :7])
            if track:
                self.q = np.array(rows[-1][:7])
            return {"proprio": self.proprio()}

    robot = JointRecorder()
    assert skill.stream_path(robot, tilt, .42) == track
    if not track:
        assert robot.logs[-1] == "arm stationary across two pour targets"
    if track:
        assert angles[-1] == 90
        peak_step = np.max(np.abs(np.diff(robot.sent, axis=0)))
        assert .023 < peak_step <= .02501
        assert np.all(np.max(np.abs(np.diff(robot.sent, axis=0)), axis=1) > 0)
        assert skill.stream_path(robot, tilt[::-1], .42)
        np.testing.assert_allclose(robot.q, tilt[0])


def test_scan_guard_checks_intermediate_elbow_against_observed_surface():
    from scipy.spatial import cKDTree
    skill = load_skill("sieve_dump/v1")
    q = np.array([.1616, -.0079, -.1281, -1.1292, -.0052, 1.104, -.7186])
    base = skill.K.planar(.1, -.3, .4)
    elbow = (base @ skill.P.fr3.frames(q)[3])[:3, 3]
    assert not skill.P.observed_path_clear([q, q], base, cKDTree([elbow]))
    assert skill.P.observed_path_clear([q, q], base, cKDTree([[3., 3., 3.]]))


def test_free_space_witness_requires_clear_depth_patch():
    skill = load_skill("sieve_dump/v1")
    cam = {"cam_to_odom": np.eye(4), "K": np.array([[20,0,10],[0,20,10],[0,0,1]]),
           "depth": np.ones((21, 21))}
    pts = np.array([[0., 0., .5], [0., 0., .96]])
    assert skill.visible_free(pts, cam).tolist() == [True, False]
    cam["depth"][13, 13] = 0
    assert not skill.visible_free(pts, cam).any()


def test_isolated_depth_preserves_thin_connected_returns():
    skill = load_skill("sieve_dump/v1")
    depth = np.zeros((7, 7))
    depth[1, 1] = .7
    depth[3:6, 4] = [.600, .608, .615]
    mask = skill.isolated_depth(depth)
    assert mask[1, 1]
    assert not mask[3:6, 4].any()


def test_outlier_requires_two_spatially_distinct_witnesses():
    skill = load_skill("sieve_dump/v1")
    def cam(x):
        T = np.eye(4)
        T[0, 3] = x
        return {"cam_to_odom": T, "K": np.array([[20,0,30],[0,20,30],[0,0,1]]),
                "depth": np.ones((61, 61))}
    source, left, right = cam(0), cam(-.2), cam(.2)
    def views(a, b):
        return [{"cameras": {"pole": a}}, {"cameras": {"pole": b}}]
    points = np.array([[0., 0., .6]])
    assert not skill.contradicted_returns(points, source, views(left, left)).item()
    assert not skill.contradicted_returns(points, source, [{"cameras": {"pole": left, "wrist": right}}]).item()
    assert skill.contradicted_returns(points, source, views(left, right)).item()
    right["depth"][:] = 0
    assert not skill.contradicted_returns(points, source, views(left, right)).item()


def test_forearm_scan_uses_surface_distance_and_checks_all_nearby_points():
    from scipy.spatial import cKDTree

    skill = load_skill("sieve_dump/v1")
    q = [.1267, .0662, -.1282, -.9371, .0105, 1., -.554]
    frames = skill.P.fr3.frames(q)
    base = np.eye(4)
    # Reconstruct the parked base from the logged carry sample of the empty trial.
    base[:2, 3] = ([.362429411, -.433166620] -
                   np.linspace(frames[3][:2, 3], frames[4][:2, 3], 25)[22])
    scan_point = np.array([.3718104, -.5345324, .8915285])
    assert skill.P.observed_clear(q, base, cKDTree([scan_point]))
    wrist = (base @ frames[5])[:3, 3]
    near_wrist = scan_point + .02 * (wrist - scan_point) / np.linalg.norm(wrist - scan_point)
    assert not skill.P.observed_clear(q, base, cKDTree([scan_point, near_wrist]))


def test_empty_carry_receding_clearance_is_point_and_link_specific(monkeypatch):
    from scipy.spatial import cKDTree

    planner = load_skill("sieve_dump/v1").P
    start = np.eye(4)
    end = start.copy()
    end[0, 3] = .1
    directions = np.vstack((np.eye(3), -np.eye(3)))
    bounds = (np.zeros(3), .18, np.full(6, .1))
    monkeypatch.setattr(planner.link_bounds, "DIRECTIONS", directions)
    monkeypatch.setattr(planner.link_bounds, "BOUNDS", {4: bounds})
    monkeypatch.setattr(planner.fr3, "frames", lambda q: [start] * 7)
    # Receding, approaching, parallel, then the 2.61 mm gap from the last stop.
    tree = cKDTree([[-.14, 0, 0], [.14, 0, 0], [0, .14, 0], [-.10261, 0, 0]])
    receding = planner.receding_carry_points([], start, end, tree)
    assert receding == {4: {0}}
    assert planner.nearest_observed([], start, tree, receding)["margin_m"] < 0
    lone = cKDTree(tree.data[:1])
    assert planner.nearest_observed([], start, lone)["margin_m"] < 0
    assert planner.nearest_observed([], start, lone, receding)["margin_m"] > 0
    assert not planner.receding_carry_points([], start, start, lone)


def test_pole_clearance_map_distinguishes_attached_wire_from_fixed_wire():
    skill = load_skill("sieve_dump/v1")
    camera = np.eye(4)
    camera[0, 3] = .4
    intrinsics = np.array([[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]])

    def scan(dx, wire_pixel):
        flange = camera.copy()
        flange[:3, 3] += [dx, 0., .48]
        depth = np.ones((101, 101))
        depth[48:53, wire_pixel] = .5
        depth[48:53, 70] = .5  # fixed cable near the gripper
        return {"proprio": {"flange_pose_odom": flange},
                "cameras": {"pole": {"depth": depth, "K": intrinsics, "cam_to_odom": camera}}}

    source = scan(0., 50)
    moved = scan(-.1, 30)
    source["cameras"]["pole"]["depth"][75, 50] = .5  # singleton
    source["cameras"]["pole"]["depth"][90, 50] = .5
    moved["cameras"]["pole"]["depth"][90, 50] = 0.  # unknown behind this singleton
    moved["cameras"]["pole"]["depth"][48:53, 85] = .5  # obstacle revealed on second pose
    old_wire = [.4, 0., .5]

    def scene():
        return skill.cooktop_scan([source, moved], [0., 0., 0.], [.4, 0.], [.6, 0.], moved)

    tree = scene()
    assert tree.query(old_wire)[0] > .04
    assert tree.query([.575, 0., .5])[0] < .001
    assert tree.query([.5, 0., .5])[0] < .001
    assert tree.query([.4, .125, .5])[0] > .04
    assert tree.query([.4, .2, .5])[0] < .001
    moved["cameras"]["pole"]["depth"][48:53, 30] = 1.  # no match where the arm moved
    assert scene().query(old_wire)[0] < .001
    moved["cameras"]["pole"]["depth"][48:53, 33] = .5  # cable flexes 15 mm relative to the flange
    assert scene().query(old_wire)[0] > .04
    source["cameras"]["pole"]["depth"][48:53, 33] = .5  # fixed cable near predicted endpoint
    assert scene().query(old_wire)[0] < .001
    moved["cameras"]["pole"]["depth"][48:53, 30] = .5
    moved["cameras"]["pole"]["depth"][50, 50] = .5  # original position still occupied
    assert scene().query(old_wire)[0] < .001

def test_clearance_map_uses_only_pole_depth():
    near = .30
    skill = load_skill("sieve_dump/v1")
    pose = np.eye(4)
    pose[0, 3] = .4
    depth = np.ones((61, 61))
    depth[30, 20:22] = near - .01
    depth[30, 30:32] = near
    depth[30, 40:42] = 2.
    cam = {"depth": depth, "K": np.array([[100., 0., 30.], [0., 100., 30.], [0., 0., 1.]]),
           "cam_to_odom": pose}
    obs = {"cameras": {"pole": cam, "wrist": {**cam, "depth": np.full_like(depth, .2)}}, "proprio": {"flange_pose_odom": pose, "gripper_width_m": .08}}
    args = ([obs], [0., 0., 0.], [.4, 0.], [.5, 0.], obs)
    tree = skill.cooktop_scan(*args)
    assert np.min(tree.data[:, 2]) == near
    assert np.max(tree.data[:, 2]) == 1.
    assert skill.cooktop_scan(*args, pole_min_depth_m=1.1) is None
    del obs["cameras"]["pole"]
    assert skill.cooktop_scan(*args) is None


@pytest.mark.parametrize("initial, decisions", [(None, ["approve"]), (False, ["reposition", "approve"])])
def test_alignment_review_resumes_same_pour(monkeypatch, initial, decisions):
    from unittest.mock import Mock

    skill = load_skill("sieve_dump/v1")
    robot = Mock()
    pose = np.eye(4)
    q = np.zeros(7)
    state = {"arm_q": q, "flange_pose_odom": pose, "base_pose_odom": [0., 0., 0.],
             "gripper_closed_cmd": True, "gripper_width_m": .002}
    robot.proprio.return_value = state
    action_iter = iter(decisions)
    def review(question, actions):
        action = next(action_iter)
        assert action in actions
        if action == "reposition":
            assert "approve" not in actions
            return {"action": action, "offset_xy_m": [.01, 0.]}
        return {"action": action}
    robot.request_review.side_effect = review
    alignment = Mock(side_effect=[initial, None])
    monkeypatch.setattr(skill, "pan_aligned", alignment)
    plan = Mock(return_value=([q, q], [q, q], [0, 100]))
    monkeypatch.setattr(skill, "planned_pour", plan)
    monkeypatch.setattr(skill.P, "segment", lambda *args: True)
    monkeypatch.setattr(skill, "stream_path", lambda *args, **kwargs: True)
    monkeypatch.setattr(skill.K, "look", lambda *args, **kwargs: {})
    monkeypatch.setattr(skill, "return_sieve", lambda *args: {"ok": True})
    result = skill.pour_and_return(robot, pose, pose, pose, pose, np.zeros(3), np.array([1, 0, 0]),
                                   .18, 100, .46, empty_trial=True)
    assert result["ok"] and result["dump_deg"] == 100
    assert plan.call_count == alignment.call_count == len(decisions)
    if len(decisions) == 2:
        assert plan.call_args.args[4][0, 3] == pytest.approx(.01)


def test_rack_spoon_recovery_and_floor_exclusion():
    import json
    r = FakeRobot()
    handle = shape(r, "spoon handle")
    start = handle.T.copy()
    got, _ = run("rack_spoon/v1", r, stage="pickup")
    assert got["ok"], got
    r.gripper_move(.078)
    handle.T = start.copy()
    handle.T[0, 3] += .08
    saved = json.dumps(got["grasp"])
    out, _ = run("rack_spoon/v1", r, stage="recover", grasp=saved)
    assert out["ok"], out
    np.testing.assert_allclose(handle.T[:3, 3], start[:3, 3], atol=.012)
    handle.T[2, 3] = -.3
    before = len(r.path)
    out, _ = run("rack_spoon/v1", r, stage="recover", grasp=saved)
    assert not out["ok"] and len(r.path) == before


def test_pour_bowl_into_relocated_pan_and_replace():
    from scipy.spatial.transform import Rotation
    from chefbot.tests.skills.cooking_fake import TABLE_Z, cylinder
    r = FakeRobot()
    r.shapes.remove(shape(r, "cup"))
    bowl = cylinder("ingredient bowl", [.49, .18, TABLE_Z], .083, .064, [170, 183, 138], solid_top=False)
    r.shapes.append(bowl)
    start = bowl.T.copy()
    pan = shape(r, "pan")
    pan.T[0, 3] += .07
    r.request_review = lambda *args, **kwargs: {"action": "approve"}
    out, _ = run("pour/bowl_v1", r, pan="pan", motion="cartesian")
    assert out["ok"], out
    tipped = [pose for _, pose in r.path if pose is not None and pose[2, 2] < .1]
    assert tipped
    assert max(np.rad2deg(np.arccos(np.clip(p[2, 2], -1, 1))) for p in tipped) == pytest.approx(120., abs=2.)
    away = pan.T[:2, 3] / np.linalg.norm(pan.T[:2, 3])
    away = Rotation.from_euler("z", -20, degrees=True).apply(np.r_[away, 0.])[:2]
    for pose in tipped:
        assert (pose[:2, 2] @ away) / np.linalg.norm(pose[:2, 2]) > .9
        lip = pose @ np.r_[away*bowl.radius, bowl.height, 1.]
        assert np.linalg.norm(lip[:2] - pan.T[:2, 3]) < .45 * pan.radius
    np.testing.assert_allclose(bowl.T, start, atol=.012)
    assert r.held is None


def test_short_bowl_tilt_retraces_to_source(monkeypatch):
    from chefbot.tests.skills.cooking_fake import TABLE_Z, cylinder
    robot = FakeRobot()
    robot.shapes.remove(shape(robot, "cup"))
    bowl = cylinder("ingredient bowl", [.49, .18, TABLE_Z], .083, .064, [170, 183, 138], solid_top=False)
    robot.shapes.append(bowl)
    start = bowl.T.copy()
    skill = load_skill("pour/bowl_v1")
    follow = skill.K.follow
    batches = 0

    def stop_partway(robot, poses, g, **kwargs):
        nonlocal batches
        batches += 1
        if batches == 5:
            state = robot.proprio()
            state["flange_pose_odom"] = np.asarray(state["flange_pose_odom"]).copy()
            state["flange_pose_odom"][0, 3] += .05
            return state
        return follow(robot, poses, g, **kwargs)

    monkeypatch.setattr(skill.K, "follow", stop_partway)
    robot.request_review = lambda *args, **kwargs: {"action": "approve"}
    result = skill.run(robot, pan="pan", motion="cartesian")
    assert not result["ok"] and result["reset"]
    assert 0 < result["angle_deg"] < 120
    np.testing.assert_allclose(bowl.T, start, atol=.012)
    assert robot.held is None


def test_bowl_joint_arc_at_kitchen_station():
    from chefbot.interface.workspace import READY, BODY
    from chefbot.embodiments.constraints import for_robot, path_violation

    skill = load_skill("pour/bowl_v1")
    K, M = skill.K, skill.M
    up = np.array([0., 0., 1.])
    target = np.array([.367, -.244, .473])
    center = np.array([.39, .27, .461])
    radius = .052
    away = K.turn(up, np.deg2rad(-20.)) @ K.unit(target * [1, 1, 0])
    side = np.cross(up, away)
    R = K.turn(np.cross(up, side), np.deg2rad(-30.)) @ K.turn(side, np.deg2rad(20.)) @ K.down_frame(side)
    rest = K.flange_for(R, center - (radius - .003)*side - .009*up)
    high = rest.copy()
    high[2, 3] += .12
    seed = M.solve(high, np.array(READY), 2.6)
    offset = center + radius*away - rest[:3, 3]
    pivot = target + .09*up
    poses = []
    for degrees in range(0, 121, 5):
        rot = K.turn(side, np.deg2rad(degrees))
        lip = skill.lip_position(pivot, side, .039, np.deg2rad(degrees), np.deg2rad(120.))
        poses.append(K.pose(rot @ R, lip - rot @ offset))
    endpoints = [pose[:3,3] + pose[:3,:3] @ R.T @ offset for pose in (poses[0], poses[-1])]
    np.testing.assert_allclose(endpoints, [pivot + .039*side, pivot - .039*side])
    counter_z = .417
    assert M.plan(seed, poses, counter_z) is None
    for pose in poses:
        pose[2, 3] += .11
    carry, arc, margin = M.plan(seed, poses, counter_z)
    assert M.path_gap([*carry, *arc], counter_z) >= .025
    assert margin > np.deg2rad(15)
    assert path_violation(for_robot(BODY), BODY.hand_m, [*carry, *arc, *arc[::-1], *carry[::-1]]) is None
    for q, desired in zip(arc, poses, strict=True):
        np.testing.assert_allclose(M.fk(q), desired, atol=.005)


@pytest.mark.parametrize("decision", ["approve", "return"])
def test_busy_bowl_grasp_holds_until_review(monkeypatch, decision):
    from chefbot.tests.skills.cooking_fake import TABLE_Z, cylinder
    robot = FakeRobot()
    robot.shapes.remove(shape(robot, "cup"))
    bowl = cylinder("ingredient bowl", [.49, .18, TABLE_Z], .083, .064, [170, 183, 138], solid_top=False)
    robot.shapes.append(bowl)
    skill = load_skill("pour/bowl_v1")
    proprio = robot.proprio
    reviews = []

    def delayed_status():
        state = proprio()
        if robot.held and not reviews:
            state["gripper_status"] = {"busy": True, "result": None}
        return state

    def review(question, actions, cameras):
        assert robot.held is not None
        assert proprio()["gripper_closed_cmd"]
        if "bowl base" in question:
            assert decision == "approve"
            return {"action": "approve"}
        assert "busy" in question and set(cameras) == {"pole", "wrist"}
        reviews.append(decision)
        return {"action": decision}

    monkeypatch.setattr(robot, "proprio", delayed_status)
    monkeypatch.setattr(robot, "request_review", review, raising=False)
    result = skill.run(robot, pan="pan", motion="cartesian")
    assert reviews == [decision]
    assert result["ok"] == (decision == "approve")
    if decision == "return":
        assert result["reason"] == "reviewer requested release at source"
    assert robot.held is None


def test_bowl_set_down_waits_for_support_approval(monkeypatch):
    from unittest.mock import Mock
    skill = load_skill("pour/bowl_v1")
    robot = Mock()
    robot.proprio.return_value = {"arm_q": [0.] * 7, "base_pose_odom": [0.] * 3, "gripper_closed_cmd": True}
    moves = Mock(side_effect=[{"reached": False}, {"reached": True}])
    opening = Mock(return_value={"gripper_width_m": .038, "gripper_closed_cmd": False})
    monkeypatch.setattr(skill.K, "move", moves)
    monkeypatch.setattr(skill.K, "open_hand", opening)
    decisions = iter(["retry", "approve"])

    def review(question, actions, cameras):
        opening.assert_not_called()
        assert moves.call_count == 1 and moves.call_args.args[2] == 1
        assert set(cameras) == {"pole", "wrist"} and "counter" in question
        return {"action": next(decisions)}

    robot.request_review.side_effect = review
    assert skill.supported_release(robot, np.eye(4), np.eye(4))
    assert robot.request_review.call_count == 2 and opening.call_count == 2


@pytest.mark.parametrize("clear", [True, False])
def test_empty_bowl_grasp_retracts_before_opening(monkeypatch, clear):
    from unittest.mock import Mock
    skill = load_skill("pour/bowl_v1")
    robot = Mock()
    robot.proprio.return_value = {"gripper_width_m": .0025, "arm_q": [0.] * 7, "base_pose_odom": [0.] * 3}
    robot.request_review.return_value = {"action": "retract_empty"}
    calls = Mock()
    monkeypatch.setattr(skill.K, "lift", calls.lift)
    monkeypatch.setattr(skill.K, "open_hand", calls.open_hand)
    monkeypatch.setattr(skill.K, "move", calls.move)
    calls.lift.return_value = {"reached": clear}
    assert skill.review_grasp(robot, "test lift") == "retract_empty"
    assert skill.retract_empty(robot)["reset"] == clear
    calls.lift.assert_called_once_with(robot, .08, 1, label="clear_empty_hand")
    assert [entry[0] for entry in calls.mock_calls] == (["lift", "open_hand"] if clear else ["lift"])


def test_open_can_into_saucepan():
    robot = FakeRobot()
    can = shape(robot, "cup")
    can.names = ("open food can",)
    can.height = .115
    can.solid_top = False
    out, _ = run("pour/can_v1", robot)
    assert out["ok"], out
    assert robot.held[0] is can
    assert out["target"]["center"][:2] == pytest.approx(PAN, abs=.02)
    poses = [P for _, P in robot.path if P is not None]
    assert min(P[2, 2] for P in poses) < np.cos(np.deg2rad(130))
    assert poses[-1][2, 2] > .99


def test_loaded_can_stops_when_width_changes_during_tilt(monkeypatch):
    robot = FakeRobot()
    shape(robot, "cup").names = ("open food can",)
    read_state = robot.proprio
    def slipping():
        state = read_state()
        if robot.held and (robot.F @ robot.held[1])[2, 2] < .9:
            state["gripper_width_m"] -= .008
        return state
    monkeypatch.setattr(robot, "proprio", slipping)
    out, _ = run("pour/can_v1", robot)
    assert out["reason"] == "can grip changed during tilt"
    assert robot.held is not None


def test_a_can_known_to_fit_is_taken_though_it_reads_wide():
    # 2026-12-09: a 7-7.5 cm tomato can, read 5.8-18 cm across from its shiny wall's depth; fits=True trusts the hand
    def can_of(radius):
        robot = FakeRobot()
        can = shape(robot, "cup")
        can.names = ("open food can",)
        can.height, can.radius, can.solid_top = .115, radius, False
        return robot, can

    robot, can = can_of(.0375)
    out, _ = run("pour/can_v1", robot)
    assert not out["ok"] and "wider than the open hand" in out["reason"]
    robot, can = can_of(.0375)
    out, _ = run("pour/can_v1", robot, fits=True)
    assert out["ok"], out
    assert robot.held[0] is can and out["pickup"]["cup"]["radius"] == pytest.approx(.0375, abs=.003)


def test_park_for_faces_the_thing_and_puts_it_straight_ahead():
    from chefbot.skills._cooking import cookkit as K

    robot = FakeRobot()
    robot.arm_only = False
    b0 = np.array(robot.proprio()["base_pose_odom"], float)
    thing = (K.planar(*b0) @ np.r_[0.6, 0.44, 0.0, 1.0])[:3]  # far ahead and to the left (run 1209-130419's can)
    p = K.park_for(robot, thing, reach_m=0.5)
    assert p["reach_m"] == pytest.approx(0.5, abs=0.02) and abs(p["aside_m"]) < 0.02
    p = K.park_for(robot, root_xy=[0.5, 0.0], reach_m=0.65)  # straight ahead already: just back up
    assert p["reach_m"] == pytest.approx(0.65, abs=0.02) and abs(p["aside_m"]) < 0.02
