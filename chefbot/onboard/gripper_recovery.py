"""Inspect gripper calibration or rehome an empty hand on the onboard computer."""
import argparse
import json
import time

import redis

from chefbot.onboard import keys as K

FIELDS = {
    "ready": K.GRIPPER_READY, "homed": K.GRIPPER_HOMED, "busy": K.GRIPPER_BUSY,
    "result": K.GRIPPER_RESULT, "mode": K.GRIPPER_MODE, "width_m": K.GRIPPER_CURRENT_WIDTH,
    "max_width_m": K.GRIPPER_MAX_WIDTH,
}


def status(client):
    state = dict(zip(FIELDS, client.mget(list(FIELDS.values()))))
    for key in ("ready", "homed", "busy"):
        state[key] = {"1": True, "0": False}.get(state[key])
    for key in ("width_m", "max_width_m"):
        if state[key] is not None:
            state[key] = float(state[key])
    return state


def recover(client, *, release=False):
    # Claim the idle hand once, including when two supervisors notice the same restart.
    with client.pipeline() as pipe:
        pipe.watch(K.GRIPPER_READY, K.GRIPPER_HOMED, K.GRIPPER_BUSY, K.GRIPPER_MODE)
        state = status(pipe)
        if state["ready"] is not True or state["busy"] is not False or state["homed"] is None:
            raise RuntimeError(f"driver unavailable, busy or calibration unknown: {state}")
        command = {}
        if release:
            maximum, width = state["max_width_m"], state["width_m"]
            if maximum is None or maximum <= 0 or width is None:
                raise RuntimeError(f"release width unavailable: {state}")
            if state["homed"] and width >= maximum - .0015:
                return state
            # Both modes open to the same target. A distinct mode makes an explicit
            # retry visible to the change-triggered driver even after stopped_short.
            mode = "m" if state["mode"] == "o" else "o"
            command = {K.GRIPPER_DESIRED_WIDTH: maximum, K.GRIPPER_DESIRED_SPEED: .05}
        else:
            if state["homed"]:
                return state
            mode = "home" if state["mode"] == "h" else "h"
        pipe.multi()
        pipe.mset({**command, K.GRIPPER_MODE: mode, K.GRIPPER_RESULT: "", K.GRIPPER_BUSY: "1"})
        pipe.execute()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        state = status(client)
        if not state["ready"] or state["mode"] != mode:
            raise RuntimeError(f"recovery interrupted: {state}")
        if state["busy"] is False:
            if ((release or state["homed"]) and state["result"] == "reached" and state["max_width_m"]
                    and state["width_m"] is not None and abs(state["max_width_m"] - state["width_m"]) <= .0015):
                return state
            raise RuntimeError(f"recovery incomplete: {state}")
        time.sleep(.1)
    raise TimeoutError(f"recovery timed out: {state}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--release", action="store_true", help="request one full opening and verify the finger gap")
    action.add_argument("--rehome-empty", action="store_true", help="cycle the fingers after verifying the hand is empty and clear")
    args = parser.parse_args()
    client = redis.Redis(decode_responses=True)
    print(json.dumps(recover(client, release=args.release) if args.rehome_empty or args.release else status(client)))
