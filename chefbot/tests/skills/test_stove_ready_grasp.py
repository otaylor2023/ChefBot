from pathlib import Path

import cv2
import numpy as np
import pytest


@pytest.fixture
def stage(monkeypatch):
    folder = Path(__file__).resolve().parents[2] / "skills/stove_controls/v1"
    monkeypatch.syspath_prepend(str(folder))
    import ready_grasp
    return ready_grasp


def test_match_requires_unique_handle(stage):
    folder = Path(stage.__file__).parent
    ref = cv2.imread(str(folder / "front_right_pole.png"))
    height, width = ref.shape[:2]
    frame = np.zeros((height + 40, width * 3, 3), np.uint8)
    assert stage.match_face(frame, "pole") is None
    frame[10:10+height, 10:10+width] = ref[:, :, ::-1]
    assert stage.match_face(frame, "pole") == (103, 32)
    frame[10:10+height, width*2:] = ref[:, :, ::-1]
    assert stage.match_face(frame, "pole") is None


class Robot:
    def __init__(self, joints, reply):
        self.joints = joints
        self.reply = reply
        self.reviews = []

    def proprio(self):
        return dict(arm_q=self.joints, gripper_closed_cmd=False, gripper_width_m=.078)

    def request_review(self, reason, actions, cameras):
        self.reviews.append((reason, cameras))
        assert self.reply in actions
        return {"action": self.reply}


def test_ready_retry_then_hold(stage, monkeypatch):
    robot = Robot(stage.READY, "retry")
    cameras, motions = [], []
    point = np.array([.8, .1, .3])

    def locate(robot, camera, expected):
        cameras.append(camera)
        if len(cameras) == 1:
            return None
        if camera == "wrist":
            np.testing.assert_equal(expected, point)
        return {}, point

    def move(robot, name, obs, target):
        motions.append(name)
        if name == "pregrasp":
            return {"ok": False, "within_wrist_alignment_range": True}
        if len(motions) == 2:
            return {"ok": False, "reason": "held grasp unconfirmed after approach", "retry_empty": True}
        return {"ok": True, "reason": "holding knob"}

    monkeypatch.setattr(stage, "locate", locate)
    assert stage.run(robot, move)["reason"] == "holding knob"
    assert cameras == ["pole", "pole", "wrist", "wrist"]
    assert motions == ["pregrasp", "grasp_and_hold", "grasp_and_hold"]
    assert len(robot.reviews) == 1 and robot.reviews[0][1] == ("pole", "wrist")


def test_start_outside_ready_requests_review_before_motion(stage):
    robot = Robot(stage.READY + 1, "return")
    result = stage.run(robot, None)
    assert not result["ok"] and result["stage"] == "ready"
    assert len(robot.reviews) == 1


@pytest.mark.parametrize("profile", ["slow", "normal"])
def test_flipped_route_to_recorded_front(stage, profile):
    from chefbot.interface.limits import arm_profile
    step_rad = arm_profile(profile)[2] / 15
    import knob_path
    front = np.array([.757243, -.013892, .343883])
    path = knob_path.flipped_pregrasp(stage.READY, front, step_rad)
    assert path is not None
    assert min(knob_path.clearance(q, front) for q in path) >= .012
    peak_step = np.max(np.abs(np.diff(path, axis=0)))
    assert .98 * step_rad <= peak_step <= step_rad + 1e-12
    flange = knob_path.fr3.flange(path[-1])
    np.testing.assert_allclose((flange @ [0, 0, stage.K.TIPS+.080, 1])[:3], front, atol=.001)
    assert path[-1, 6] < np.deg2rad(-130)


def test_flipped_grasp_refines_position_before_shallow_close(stage, monkeypatch):
    robot = Robot(stage.READY, "return")
    pole = np.array([.75, -.01, .34])
    wrist = np.array([.72, -.03, .32])
    motions = []

    def locate(robot, camera, expected, reference=None, tolerance=.055):
        if camera == "pole":
            return {}, pole
        np.testing.assert_equal(expected, wrist if motions[-1] == "align_grip" else pole)
        return {}, wrist

    def move(robot, name, obs, target, **kwargs):
        motions.append(name)
        if name == "grasp_and_hold":
            assert kwargs["insertion_goal"] == .014
        return {"ok": True}

    monkeypatch.setattr(stage, "locate", locate)
    assert stage.run(robot, move, flipped=True)["ok"]
    assert motions == ["flipped_pregrasp", "align_grip", "grasp_and_hold"]


@pytest.mark.parametrize("roll,delta", [(0., 270.), (270., -270.)])
def test_one_grasp_covers_full_dial_at_recorded_front(stage, roll, delta):
    import knob_path
    front = np.array([.757243, -.013892, .343883])
    path = knob_path.pregrasp(stage.READY, front, .015, roll, delta)
    assert path is not None
    assert knob_path.available_turn(path[-1, 6], delta) == delta
    assert np.max(np.abs(np.diff(path, axis=0))) <= .015 + 1e-12

def test_return_descent_avoids_recorded_counter_contact(stage):
    import knob_path
    front = np.array([.757577, -.018347, .322843])
    stopped = [-.149119, .401602, .124581, -2.09608, -.0386322, 4.30542, 2.23118]
    assert knob_path.clearance(stopped, front) < 0
    path = knob_path.pregrasp(stage.READY, front, .015, 270., -270.)
    assert path is not None
    assert min(knob_path.clearance(q, front) for q in path) > 0


@pytest.mark.parametrize("selection,expected", [
    ({"burner": "front_left"}, "left_knob_aligned"),
    ({"burner": "front_right"}, "right_knob_aligned"),
    ({}, "right_knob_aligned"),
])
def test_setting_starts_at_mapped_knob(selection, expected):
    from chefbot import skills
    from chefbot.environments.real.build_map import load_places
    from chefbot.runtime.run_real import REPO, default_start_place

    manifest = skills.load("stove_controls/v1").manifest
    real = manifest["real"]
    assert "set_level" not in real["current_pose_stages"]
    assert "release_knob" in real["current_pose_stages"]
    assert default_start_place(manifest, {"stage": "set_level", **selection}) == expected
    assert expected in load_places(REPO / real["map"])


@pytest.mark.parametrize("contact", [True, False])
def test_open_finger_approach_slows_at_knob(stage, monkeypatch, contact):
    from unittest.mock import Mock
    from chefbot.skills.stove_controls.v1 import main as knob

    robot = Mock()
    flange = np.eye(4)
    target = np.array([0., 0., knob.K.TIPS + .035])
    positions = []
    state = {"flange_pose_odom": flange, "gripper_status": {"result": "held"}, "gripper_width_m": .014}
    robot.proprio.side_effect = lambda: state
    monkeypatch.setattr(knob.K, "_root_inv", lambda robot: np.eye(4))
    monkeypatch.setattr(knob.K, "baseline_force", lambda robot: np.zeros(3))
    monkeypatch.setattr(knob.K, "look", lambda *a, **kw: {})
    monkeypatch.setattr(knob.time, "sleep", lambda t: None)
    withdraw = Mock()
    monkeypatch.setattr(knob.K, "move", withdraw)

    def advance(rows):
        row, = rows
        positions.append(row[2])
        flange[2, 3] = row[2]
        state["ee_wrench_odom"] = [0, 0, 9 if contact and row[2] >= .035 else 0]
        return {"proprio": state}

    robot.act_arm.side_effect = advance
    result = knob._at_target(robot, "grasp_and_hold", {"proprio": {"linear_step_limit_m": .1/15}},
                             target, insertion_goal=.014)
    steps = np.diff([0., *positions])
    assert max(steps) <= .025/15 + 1e-12
    assert max(steps[np.array(positions) > .025 + 1e-10]) <= .012/15 + 1e-12
    if contact:
        assert result["reason"] == "contact during open-finger approach"
        robot.gripper_grasp.assert_not_called()
        withdraw.assert_called_once()
    else:
        assert result["ok"]
        robot.gripper_grasp.assert_called_once()


def test_wrist_refinement_requires_raised_handle(stage, monkeypatch):
    rgb = np.zeros((480, 640, 3), np.uint8)
    depth = np.full(rgb.shape[:2], .20)
    cam = dict(rgb=rgb, depth=depth, K=np.eye(3), cam_to_odom=np.eye(4))
    circles = np.array([[[388., 395., 68.], [600., 389., 58.]]], dtype=np.float32)
    monkeypatch.setattr(stage.cv2, "HoughCircles", lambda *args, **kwargs: circles)
    seed = (324, 344)  # The off-center match from the failed right-knob run.
    assert stage.wrist_handle_pixel(cam, seed, np.array([0, 0, 1])) is None
    depth[355:434, 384:400] = .187
    assert stage.wrist_handle_pixel(cam, seed, np.array([0, 0, 1])) == (388, 395)


@pytest.mark.parametrize("confirmed", [True, False])
def test_setting_rechecks_handle_after_centering(stage, monkeypatch, confirmed):
    import settings
    from unittest.mock import Mock
    flange = np.eye(4)
    front = np.array([.030, 0., stage.K.TIPS + .036])
    before = {"proprio": {"flange_pose_odom": flange.copy()}}
    flange[0, 3] = .030
    after = {"proprio": {"flange_pose_odom": flange}}
    lookup = Mock(return_value=(after, front) if confirmed else None)
    monkeypatch.setattr(settings, "landmarks", lookup)
    align = Mock(return_value={"ok": True})
    robot = Mock()
    result = settings.centered_handle(robot, align, "front_right", before, front)
    align.assert_called_once_with(robot, "align_grip", before, front)
    lookup.assert_called_once_with(robot, "front_right", "wrist", front, .012)
    assert (result is not None) == confirmed
