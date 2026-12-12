from unittest.mock import Mock

import numpy as np
import pytest

from chefbot.tests.skills.cooking_run import load_skill


def carton():
    x, z = np.meshgrid(np.linspace(.34, .50, 50), np.linspace(.80, 1.04, 50))
    return {"points": np.column_stack([x.ravel(), np.full(x.size, .30), z.ravel()]),
            "cam": {"cam_to_odom": np.eye(4)}, "top": 1.04, "bottom": .80}


@pytest.mark.parametrize("angle", [-115, -45, 60, 92])
def test_fridge_push_follows_face_and_ends_at_seam(angle):
    m = load_skill("close/fridge_right_v1")
    hinge = np.array([.5, .3, 1.5])
    closed = np.array([.45, 0., 0.])
    contact = hinge + m.K.turn(m.UP, np.deg2rad(angle)) @ closed
    contact[2] = .95
    path = m.door_path(hinge, hinge + closed, contact)
    tips = np.array([F[:3, 3] + F[:3, 2] * m.K.TIPS for F in path])
    np.testing.assert_allclose(tips[0], contact)
    np.testing.assert_allclose(tips[-1], [.95, .3, .95])
    np.testing.assert_allclose(np.linalg.norm(tips[:, :2] - hinge[:2], axis=1), .45)
    assert max(np.linalg.norm(np.diff(tips, axis=0), axis=1)) <= .0151
    assert np.all(np.sum(np.diff(tips, axis=0) * np.array([F[:3, 2] for F in path[:-1]]), axis=1) > 0)


def test_carton_lip_stays_centered_and_bottom_clears_rim():
    m = load_skill("pour/pasta_box_v1")
    grip, lip, axis, height = m.carton_geometry(carton(), .045, np.zeros(2))
    assert lip[0] > .48 and grip[0] < .39
    assert grip[1] == pytest.approx(.3225)
    R = m.K.hand_frame(axis, np.cross(m.UP, axis))
    rim = {"center": [.6, .1, .88], "top": .88}
    for angle in np.linspace(0., np.deg2rad(120.), 30):
        F = m.pour_pose(R, lip - grip, axis, rim, height, angle)
        rot = F[:3, :3] @ R.T
        lip_now = F[:3, 3] + m.K.PADS * F[:3, 2] + rot @ (lip - grip)
        np.testing.assert_allclose(lip_now[:2], rim["center"][:2])
        assert (lip_now - rot @ (height * m.UP))[2] > rim["top"]


def test_mesh_target_uses_rim_height_and_rejects_edge():
    m = load_skill("pour/pasta_box_v1")
    robot = Mock()
    rim = {"center": [.4, .3, .9], "radius": .1, "top": .9}
    ray = {"action": "point", "origin": [.4, .3, 1.3], "depth_m": .8}
    robot.request_review.side_effect = [dict(ray, direction=[.22, 0, -1]),
                                        dict(ray, direction=[.05, 0, -1])]
    picked = m.select_mesh_target(robot, rim, .045)
    assert robot.request_review.call_count == 2
    np.testing.assert_allclose(picked["center"], [.42, .3, .9])
    assert rim["center"] == [.4, .3, .9]


@pytest.mark.parametrize(("grasp_result", "miss_m"), [("held", 0.), ("refused", 0.), ("held", .065)])
def test_pasta_sequence_checks_grip_and_lip_before_tilting(monkeypatch, grasp_result, miss_m):
    m = load_skill("pour/pasta_box_v1")
    robot = Mock()
    robot.proprio.return_value = {"base_pose_odom": [0, 0, 0]}
    point = {"action": "point", "origin": [.42, .3, 1.3], "direction": [0, 0, -1]}
    robot.request_review.side_effect = lambda q, actions, **kw: point if "point" in actions else {"action": actions[0]}
    state = {"reached": True, "gripper_width_m": .044, "gripper_closed_cmd": True,
             "gripper_status": {"busy": False, "result": grasp_result}}
    for name, value in {"look": {}, "find_container": {"radius": .12, "center": [.4, .3, .9], "top": .9},
                        "find": [carton()], "open_hand": {"gripper_width_m": .078},
                        "grasp": state, "move": state, "follow": state, "hold": state}.items():
        monkeypatch.setattr(m.K, name, Mock(return_value=value))
    monkeypatch.setattr(m.K, "near_turn", lambda robot, R: R)
    grip, lip, axis, height = m.carton_geometry(carton(), .045, np.zeros(2))
    rot = m.K.hand_frame(axis, np.cross(m.UP, axis))
    tilt = m.K.turn(np.cross(m.UP, axis), np.deg2rad(120.))
    grasp_pose = m.K.flange_for(rot, grip)
    monkeypatch.setattr(m.M, "fk", lambda q: grasp_pose.copy())
    state.update(arm_q=np.zeros(7), base_pose_odom=[0, 0, 0], flange_pose_odom=grasp_pose)
    local_corner = lip - grip + .0225 * np.cross(m.UP, axis)
    target = np.array([.42, .3, 1.])
    carried = m.K.flange_for(rot, target - local_corner + [miss_m, 0, 0])
    robot.proprio.side_effect = [{"base_pose_odom": [0, 0, 0]}, dict(state, flange_pose_odom=carried)]
    held = dict(state, flange_pose_odom=m.K.flange_for(tilt @ rot, target - tilt @ local_corner))
    monkeypatch.setattr(m.K, "hold", Mock(return_value=held))
    clearance = Mock(base=np.eye(4), support=.8)
    monkeypatch.setattr(m, "CartonClearance", Mock(return_value=clearance))
    monkeypatch.setattr(m, "plan_lift", Mock(return_value=[np.zeros(7)]))
    arc = np.array([np.zeros(7), np.ones(7)])
    monkeypatch.setattr(m, "plan_pour", Mock(return_value=(55, ([np.zeros(7)], arc, .4))))
    monkeypatch.setattr(m.M, "stream", Mock(return_value=True))
    result = m.run(robot)
    assert result["ok"] == (grasp_result == "held" and miss_m == 0)
    if result["ok"]:
        assert result["carton_held_upright"]
        assert result["measured_tilt_deg"] == pytest.approx(120.)
        np.testing.assert_array_equal(m.M.stream.call_args.args[1], arc[::-1])
        assert m.K.hold.call_count == 1
    elif miss_m:
        assert "missed the selected mesh point" in result["reason"]
        assert m.M.stream.call_count == 3  # lift, raise and carry only
    else:
        assert m.K.move.call_count == 2
        m.K.follow.assert_not_called()
    m.K.open_hand.assert_called_once()


@pytest.mark.parametrize("force,confirmed", [(0., True), (0., False), (25., False)])
def test_fridge_requires_visual_confirmation_and_interrupts_on_force(monkeypatch, force, confirmed):
    m = load_skill("close/fridge_right_v1")
    robot = Mock()
    reviews = iter(["approve", "approve" if confirmed else "return"])
    robot.request_review.side_effect = lambda *args, **kw: {"action": next(reviews)}
    monkeypatch.setattr(m, "point", Mock(side_effect=[np.array(p) for p in
                        ([.5, .3, 1.5], [.95, .3, 1.3], [.5, .75, .95])]))
    monkeypatch.setattr(m.K, "near_turn", lambda robot, R: R)
    for name, value in {"open_hand": {"gripper_width_m": .078}, "move": {"reached": True},
                        "baseline_force": np.zeros(3), "force": ({}, np.array([force, 0., 0.]))}.items():
        monkeypatch.setattr(m.K, name, Mock(return_value=value))
    assert m.run(robot)["ok"] == confirmed
    if force:
        assert m.K.move.call_count == 2

def test_carton_recorded_full_tilt_from_lifted_grasp():
    m = load_skill("pour/pasta_box_v1")
    q = np.array([.455417, .319724, -.748129, -1.53634, 1.73171, 1.33464, -.980989])
    F = m.M.fk(q)
    state = {"arm_q": q, "flange_pose_odom": F, "base_pose_odom": [0., 0., 0.]}
    direction = m.K.unit([*F[:2, 2], 0.])
    delta = .10 * direction + .095 * m.UP
    rim = {"center": [.281, .419, .563], "top": .563}
    diagonal, (_, arc, _) = m.plan_pour(state, F[:3, :3], delta, direction, rim, .21, .045, 120., .435)
    assert diagonal != 0
    final = m.M.fk(arc[-1])
    turned = final[:3, :3] @ F[:3, :3].T
    assert np.degrees(np.arccos((turned @ m.UP)[2])) == pytest.approx(120, abs=1)
    corner = delta + np.sign(diagonal) * .0225 * np.cross(m.UP, direction)
    actual = final[:3, 3] + m.K.PADS * final[:3, 2] + turned @ corner
    np.testing.assert_allclose(actual[:2], rim["center"][:2], atol=.003)


def test_carton_swept_volume_on_recorded_pour():
    m = load_skill("pour/pasta_box_v1")
    q = np.array([.455417, .319724, -.748129, -1.53634, 1.73171, 1.33464, -.980989])
    F = m.M.fk(q)
    state = {"arm_q": q, "flange_pose_odom": F, "base_pose_odom": [0., 0., 0.]}
    forward = m.K.unit([*F[:2, 2], 0.])
    grip = F[:3, 3] + m.K.PADS * F[:3, 2]
    delta = .10 * forward + .095 * m.UP
    rim = {"center": [.281, .419, .563], "top": .563, "radius": .12}
    pot = dict(rim, radius=.15)
    extrinsics = np.eye(4)
    extrinsics[:3, 3] = [1.3, .8, -.2]
    obs = {"cameras": {"pole": {"depth": np.ones((1, 1)), "K": np.eye(3), "cam_to_odom": extrinsics}}}
    clearance = m.CartonClearance(state, grip, grip+delta, forward, .21, .045, rim, pot, obs)
    raised = m.plan_lift(q, F[2, 3]+.10)
    assert raised is not None and clearance.path_clear(raised, pickup=True)
    start = dict(state, arm_q=raised[-1], flange_pose_odom=m.M.fk(raised[-1]))
    choice = m.plan_pour(start, F[:3, :3], delta, forward, rim, .21, .045, 120.,
                         clearance.support, clearance.path_clear)
    assert choice is not None
    _, (carry, arc, _) = choice
    assert clearance.path_clear(arc[::-1])
    # Add an observed obstacle in the middle of the carton at an intermediate tilt.
    mid = m.M.fk(arc[len(arc)//2])
    extrinsics[:3, 3] = mid[:3, 3] + mid[:3, :3] @ clearance.local_center - m.UP
    obstructed = m.CartonClearance(state, grip, grip+delta, forward, .21, .045, rim, pot, obs)
    assert not obstructed.path_clear(arc)
    # A wider, taller pot can intersect the body even with a valid sieve model.
    extrinsics[:3, 3] = [1.3, .8, -.2]
    taller = dict(pot, top=.8)
    blocked = m.CartonClearance(state, grip, grip+delta, forward, .21, .045, rim, taller, obs)
    assert not blocked.clear(arc[0])
