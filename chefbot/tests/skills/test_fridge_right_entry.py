from unittest.mock import Mock

import numpy as np
import pytest

from chefbot import skills
from chefbot.runtime.run_real import default_start_place
from chefbot.skills.open_fridge.fr3_fridge1_v163_stock import main as fridge


def test_open_right_from_default_stage():
    manifest = skills.load("open_fridge/fr3_fridge1_v163_stock").manifest
    assert default_start_place(manifest, {"door": "right"}) == "fridge_right"
    assert default_start_place(manifest, {"door": "left"}) == "fridge_left"
    assert default_start_place(manifest, {}) == "fridge_left"


def test_low_guided_pose_returns_before_closing():
    robot = Mock()
    pose = np.eye(4)
    pose[:3, 3] = [.321, -.025, .541]
    robot.proprio.return_value = {"gripper_width_m": .078, "flange_pose_odom": pose}
    assert fridge.guided_right(robot)["reason"] == "guided grasp is outside the upper handle height"
    robot.gripper_grasp.assert_not_called()
    robot.act.assert_not_called()


@pytest.mark.parametrize("reached", [False, True])
def test_upper_view_requires_measured_posture_before_grasp_review(monkeypatch, reached):
    robot = Mock()
    robot.proprio.return_value = {"arm_q": fridge.READY_Q, "gripper_width_m": .078, "joint_step_limit_rad": .025}

    def move(rows):
        rows = np.array(rows)
        assert np.all(rows[:, 7] == 0)
        assert np.max(np.abs(np.diff(rows[:, :7], axis=0))) <= .025
        return {"proprio": {"arm_q": rows[-1, :7] if reached else fridge.READY_Q}}

    robot.act_joints.side_effect = move
    guided = Mock(return_value={"ok": True})
    monkeypatch.setattr(fridge, "guided_right", guided)
    assert fridge.upper_right_view(robot)["ok"] == reached
    assert guided.called == reached
