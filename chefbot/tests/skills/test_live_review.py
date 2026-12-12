import json
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from chefbot.runtime.review import submit, wait_for_review


def test_local_review_waits_for_scoped_decision(tmp_path):
    host = SimpleNamespace(fault=None, step_count=10, proprio=lambda: {"step": 10},
                           rgbd=lambda cams: {"pole": {"rgb": np.zeros((4, 4, 3), np.uint8)}})
    with ThreadPoolExecutor() as pool:
        future = pool.submit(wait_for_review, host, tmp_path, "Is the pan aligned?", ["retry", "reposition"],
                             ["pole"], time.time() + 5, None)
        for _ in range(100):
            requests = list(tmp_path.glob("reviews/*/request.json"))
            if requests:
                break
            time.sleep(.02)
        request = requests[0]
        folder = request.parent
        assert (folder / json.loads(request.read_text())["images"][0]).is_file()
        with pytest.raises(ValueError):
            submit(folder, "approve")
        with pytest.raises(ValueError):
            submit(folder, "reposition", [.03, .03])
        assert not future.done()
        submit(folder, "reposition", [.01, 0.])
        assert future.result()["offset_xy_m"] == [.01, 0.]
        with pytest.raises(ValueError):
            submit(folder, "retry")


def test_pixel_reply_uses_geometry_of_displayed_camera(tmp_path):
    T = np.eye(4)
    T[:3, 3] = [1, 2, 3]
    frame = dict(rgb=np.zeros((4, 6, 3), np.uint8), depth=np.full((4, 6), .7),
                 cam_to_odom=T, K=np.diag([2., 4., 1.]))
    host = SimpleNamespace(fault=None, step_count=0, proprio=lambda: {}, rgbd=lambda _: {"wrist": frame})
    with ThreadPoolExecutor() as pool:
        future = pool.submit(wait_for_review, host, tmp_path, "Select", ["point", "return"],
                             ["wrist"], time.time() + 5, None)
        for _ in range(100):
            files = list(tmp_path.glob("reviews/*/request.json"))
            if files:
                break
            time.sleep(.02)
        folder = files[0].parent
        for camera, pixel in [("pole", [0, 0]), ("wrist", [6, 2]), ("wrist", [-1, 0])]:
            with pytest.raises(ValueError):
                submit(folder, "point", camera=camera, pixel=pixel)
        submit(folder, "point", camera="wrist", pixel=[4, 2])
        reply = future.result()
        np.testing.assert_allclose(reply["origin"], [1, 2, 3])
        np.testing.assert_allclose(reply["direction"], [2, .5, 1])
        assert reply["depth_m"] == .7


def test_agent_review_uses_displayed_frame_and_validated_answer(tmp_path):
    from unittest.mock import Mock
    from chefbot.runtime.agent_skills import planner_review
    frame = {"rgb": np.zeros((5, 8, 3), dtype=np.uint8), "K": np.eye(3),
             "cam_to_odom": np.eye(4), "depth": np.full((5, 8), .6)}
    host = SimpleNamespace(fault=None, step_count=0, proprio=lambda: {}, rgbd=lambda _: {"pole": frame})
    llm, session = Mock(), Mock()
    session.totals = SimpleNamespace(cost_usd=0., prompt_tokens=0, completion_tokens=0)
    session.config.max_llm_cost_usd = 1.
    llm.chat.return_value = SimpleNamespace(text='{"action":"point","camera":"pole","pixel":[3,2]}',
                                            cost_usd=.01, prompt_tokens=3, completion_tokens=5)
    answer = wait_for_review(host, tmp_path, "Select the knob", ["point", "return"], ["pole"], time.time()+3,
                             None, reviewer=lambda *a: planner_review(llm, session, *a))
    assert answer["pixel"] == [3, 2] and answer["depth_m"] == .6
    assert session.totals.cost_usd == .01
    content = llm.chat.call_args.args[0][0]["content"]
    assert content[-1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_terminal_handoff_preserves_reason_when_state_unavailable(tmp_path):
    from unittest.mock import Mock
    from chefbot.runtime.episode import terminal_handoff
    host = Mock()
    host.proprio.side_effect = RuntimeError("driver offline")
    host.rgbd.return_value = {"pole": {"rgb": np.zeros((5, 8, 3), np.uint8)}}
    result = terminal_handoff(host, tmp_path, "grasp uncertain", ["pole"])
    assert result["state_error"] == "driver offline" and result["reason"] == "grasp uncertain"
    assert result["images"] == [str(tmp_path / "handoff_pole.png")]
