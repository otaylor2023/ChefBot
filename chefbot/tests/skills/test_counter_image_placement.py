from unittest.mock import Mock
import numpy as np
import pytest

from chefbot.tests.skills.cooking_run import load_skill


def scene():
    pose = np.diag([1., -1., -1., 1.])
    pose[:3, 3] = [.4, .15, 1.]
    return {"depth": np.full((101, 101), .6), "cam_to_odom": pose,
            "K": np.array([[200., 0., 50.], [0., 200., 50.], [0., 0., 1.]])}


@pytest.mark.parametrize("depth", [.6, None])
def test_point_with_and_without_direct_depth(depth):
    skill = load_skill("set_down/v1")
    reply = {"origin": [.4, .15, 1], "direction": [.025, -.05, -1], "depth_m": depth}
    point = skill.placement_center(reply, {"wrist": scene()}, .8, .082, .4)
    np.testing.assert_allclose(point, [.415, .12, .4])


@pytest.mark.parametrize("issue", ["edge", "occupied", "missing"])
def test_point_needs_flat_clear_support(issue):
    skill = load_skill("set_down/v1")
    cam = scene()
    if issue == "edge":
        cam["depth"][:, :50] = 0.
    elif issue == "occupied":
        cam["depth"][46:56, 52:63] -= .04
    else:
        cam["depth"][:] = 0.
    reply = {"origin": [.4, .15, 1], "direction": [0, 0, -1], "depth_m": None}
    assert skill.placement_center(reply, {"pole": cam}, .8, .082, .4) is None


@pytest.mark.parametrize("how,approve,opens", [("force", False, True), ("travel", False, False), ("travel", True, True)])
def test_image_placement_handoff(monkeypatch, how, approve, opens):
    skill = load_skill("set_down/v1")
    robot = Mock()
    p = dict(gripper_width_m=.001, gripper_closed_cmd=True, gripper_status={"busy": False}, base_pose_odom=[0, 0, 0])
    robot.proprio.return_value = p
    robot.observe.return_value = {"cameras": {"wrist": scene()}}
    selected = dict(action="point", camera="wrist", pixel=[50, 50], origin=[.4, .15, 1.],
                    direction=[0., 0., -1.], depth_m=.6)
    robot.request_review.side_effect = [selected, {"action": "approve" if approve else "return"}]
    F = np.eye(4)
    F[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    F[2, 3] = .8
    monkeypatch.setattr(skill.K, "flange", lambda r: F.copy())
    moves = []
    def move(r, target, g, label):
        moves.append((label, target.copy()))
        F[:] = target
        return {"reached": True}
    monkeypatch.setattr(skill.K, "move", move)
    def touch(*args, **kwargs):
        F[2, 3] = .468
        return p, .03, how
    monkeypatch.setattr(skill.K, "press_along", touch)
    opening = Mock(return_value={"gripper_width_m": .078})
    monkeypatch.setattr(skill.K, "open_hand", opening)
    monkeypatch.setattr(skill.K, "look", Mock())
    monkeypatch.setattr(skill.K, "lift", Mock())
    result = skill.run(robot, where="image", radius_m=.082, grasp_above_bottom_m=.068)
    assert result["ok"] == opens and opening.called == opens
    # The click specifies the bowl center. The pads land one radius behind it.
    down = dict(moves)["down"]
    np.testing.assert_allclose((down[:3, 3]+skill.K.PADS*down[:3, 2])[:2], [.318, .15])
    assert robot.request_review.call_count == (1 if how == "force" else 2)


@pytest.mark.parametrize("direct,expected", [
    ({"ok": True}, ["retreat", "direct"]),
    ({"ok": False, "status": "no_path", "moved": False}, ["retreat", "direct", "aisle", "stove-counter"]),
    ({"ok": False, "status": "blocked", "moved": True}, ["retreat", "direct"]),
])
def test_stove_delivery_routes(monkeypatch, tmp_path, direct, expected):
    from chefbot.skills.go_to.fridge_bowl_counter_v1 import main as delivery
    from chefbot.interface.types import Pose2D

    places = {"fridge_shelf": dict(x=3.3, y=-1.69, yaw_deg=-6),
              "counter_north": dict(x=.86, y=-3.89, yaw_deg=-93)}
    env = Mock()
    env.localization.return_value.mocap_pose = Pose2D(3.3, -1.69, np.deg2rad(-6))
    monkeypatch.setattr(delivery, "load", lambda _: (None, places))
    monkeypatch.setattr(delivery.nav, "shelf_docking_grid", lambda *args, **kw: None)
    legs = []
    def carry(env, out, grid, shelf, target, name, approach=0.):
        legs.append(name)
        if name in ("direct", "stove-counter"):
            assert target.x == .86 and target.y == -3.89
        return direct if name == "direct" else {"ok": True}
    monkeypatch.setattr(delivery, "carry", carry)
    result = delivery.deliver(env, tmp_path, tmp_path)
    assert legs == expected
    assert result["ok"] == (direct["ok"] or expected[-1] == "stove-counter")
