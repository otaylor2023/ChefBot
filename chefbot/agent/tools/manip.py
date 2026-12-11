"""Manipulation tools: pick (the pick_up skill), place, open, close, holding, cover / uncover, crack, check_doneness.

Like the nav tools, these only choose what to act on (a visible id); the
robot layer decides how. Nothing here knows a grasp pose or a joint angle.
"""

from __future__ import annotations

import math

from chefbot.agent.tools.nav import NavTools
from chefbot.agent.world.detections import DetectionEntry
from chefbot.agent.world.kitchen import YOU
from chefbot.interface.robot_api import LIFT_OUT, LOWER_INTO, POUR_INTO, RELEASE, SQUEEZE, STIR, RobotAPI
from chefbot.interface.types import Detection, MotionResult, MotionStatus, ToolResult


class ManipTools:
    def __init__(self, robot: RobotAPI, nav: NavTools):
        self._robot = robot
        self._nav = nav  # shares the detections, the map and the held object

    # -- pick / place ---------------------------------------------------------

    def pick(self, id: str, wait: bool = True) -> ToolResult:
        nav = self._nav
        entry = nav.visible_entry(id)
        if isinstance(entry, ToolResult):
            return entry
        if nav.held is not None:
            return ToolResult(
                False,
                MotionStatus.ALREADY_HOLDING,
                f'Already holding {nav.held["id"]}; place it somewhere before picking up something else.',
            )

        def on_done(result: MotionResult) -> None:
            if self._robot.get_held() is None:
                return
            # In the gripper now: it is no longer a thing in the scene to align to or pick.
            nav.held = {"id": entry.map_name or entry.id, "label": entry.label}
            nav.detections.remove(entry.id)
            if entry.map_name is not None:
                nav._map.remove(entry.map_name)
            nav.record_pick(nav.held["id"])

        self._robot.pick(_detection(entry))
        return nav.motion_tool_result(wait, f'pick_up("{id}")', {"id": id}, on_done)

    def place(self, id: str, wait: bool = True) -> ToolResult:
        nav = self._nav
        entry = nav.visible_entry(id)
        if isinstance(entry, ToolResult):
            return entry
        if nav.held is None:
            return ToolResult(False, MotionStatus.NOT_HOLDING, "The gripper is not holding anything.")
        held = nav.held

        def on_done(result: MotionResult) -> None:
            if self._robot.get_held() is None:
                nav.held = None
                nav.tool_use.update(lowered_into=None, squeezing=False)
                if result.status == MotionStatus.SUCCESS:
                    nav.record_place(held["id"], entry)  # back on the map, where you put it
                # (dropped: it shows up again in the next detect)

        self._robot.place(_detection(entry))
        return nav.motion_tool_result(wait, f'place("{id}")', {"id": id, "object": held["id"]}, on_done)

    def check_doneness(self, id: str) -> ToolResult:
        """Look into a visible pan, pot, bowl or appliance and say how cooked the food in it is."""
        nav = self._nav
        entry = nav.visible_entry(id)
        if isinstance(entry, ToolResult):
            return entry
        foods = nav._detector.doneness(_detection(entry))
        if foods is None:
            return ToolResult(False, "unsupported", "This robot's camera cannot judge how cooked food is.")
        if not foods:
            return ToolResult(True, None, f"There is no food in {id}.", {"id": id, "foods": []})
        parts = []
        for food in foods:
            stages = food.get("stages") or []
            if food.get("abstract"):   # simulated bookkeeping: its stage after seconds of heat, and when the next comes
                what = f'{food["label"]}' + (f' ({food["amount"]})' if food.get("amount") else "")
                if food.get("stage"):
                    at = ", ".join(f"{k} at {v}" for k, v in (food.get("at") or {}).items())
                    what += f': {food["stage"]} after {food["heat"]} of heat (simulated; {at})'
                parts.append("ABSTRACT " + what + "".join(f", {n}" for n in food.get("notes") or []))
                continue
            order = f" (stages: {', '.join(stages)})" if stages else ""
            parts.append(f'{food["label"]}: {food["stage"]}{order}')
        return ToolResult(True, None, f"In {id}: " + "; ".join(parts) + ".", {"id": id, "foods": foods})

    def holding(self) -> ToolResult:
        held = self._nav.held
        if held is None:
            return ToolResult(True, None, "Holding nothing.", {"holding": None})
        return ToolResult(True, None, f'Holding {held["id"]}.', {"holding": dict(held)})

    # -- open / close -----------------------------------------------------------

    def open(self, id: str, wait: bool = True) -> ToolResult:
        return self._actuate(id, True, wait)

    def close(self, id: str, wait: bool = True) -> ToolResult:
        return self._actuate(id, False, wait)

    def _actuate(self, id: str, open: bool, wait: bool) -> ToolResult:
        verb = "open" if open else "close"
        entry = self._nav.visible_entry(id)
        if isinstance(entry, ToolResult):
            return entry
        self._robot.actuate_fixture(_detection(entry), open)

        def on_done(result: MotionResult) -> None:
            if result.status == MotionStatus.SUCCESS:
                self._nav.record_state(entry, "open" if open else "closed")

        return self._nav.motion_tool_result(wait, f'{verb}("{id}")', {"id": id}, on_done)


class KitchenTools:
    """turn_on / turn_off: burners and appliances (AGENT_SPEC §7.1); cover / uncover: a lid on a pot or pan; crack: the held
    egg into a pan, pot or bowl (RoboCasa, scripted)."""

    def __init__(self, robot: RobotAPI, nav: NavTools):
        self._robot = robot
        self._nav = nav

    def turn_on(self, id: str, wait: bool = True) -> ToolResult:
        return self._power(id, True, wait)

    def turn_off(self, id: str, wait: bool = True) -> ToolResult:
        return self._power(id, False, wait)

    def _power(self, id: str, on: bool, wait: bool) -> ToolResult:
        entry = self._nav.visible_entry(id)
        if isinstance(entry, ToolResult):
            return entry
        self._robot.set_power(_detection(entry), on)

        def on_done(result: MotionResult) -> None:
            if result.status == MotionStatus.SUCCESS:
                self._nav.record_state(entry, "on" if on else "off")

        return self._nav.motion_tool_result(wait, f'turn_{"on" if on else "off"}("{id}")', {"id": id}, on_done)

    def cover(self, id: str, lid: str | None = None, wait: bool = True) -> ToolResult:
        nav = self._nav
        entry = nav.visible_entry(id)
        if isinstance(entry, ToolResult):
            return entry
        lid_entry = None
        if lid is not None:
            lid_entry = nav.visible_entry(lid)
            if isinstance(lid_entry, ToolResult):
                return lid_entry
        held = nav.held if nav.held is not None and nav.held["label"].endswith("lid") else None

        def on_done(result: MotionResult) -> None:
            if result.status != MotionStatus.SUCCESS:
                if held is not None and self._robot.get_held() is None:
                    nav.held = None  # let go of it; it shows up again in the next detect
                return
            if held is not None:
                nav.held = None
                nav.record_place(held["id"], entry)
            elif lid_entry is not None:
                nav.record_place(lid_entry.map_name or lid_entry.id, entry)
            else:  # the robot took the nearest free lid within 1 m of the pot (as the robot does): that one is on it now
                pot_xy = entry.target_world
                lids = [e for e in nav._map.list() if e.kind == "object" and "lid" in e.name
                        and (nav.kitchen.where.get(e.name) is None or nav.kitchen.where[e.name].value != (entry.map_name or entry.id))]  # fmt: skip
                near = min(lids, key=lambda e: math.dist(e.location, pot_xy[:2]), default=None)
                if near is not None and math.dist(near.location, pot_xy[:2]) <= 1.0:
                    nav.record_place(near.name, entry)

        self._robot.set_cover(_detection(entry), True, _detection(lid_entry) if lid_entry is not None else None)
        what = f'cover("{id}", "{lid}")' if lid else f'cover("{id}")'
        return nav.motion_tool_result(wait, what, {"id": id, **({"lid": lid} if lid else {})}, on_done)

    def uncover(self, id: str, wait: bool = True) -> ToolResult:
        entry = self._nav.visible_entry(id)
        if isinstance(entry, ToolResult):
            return entry
        nav = self._nav
        pot = entry.map_name or entry.id

        def on_done(result: MotionResult) -> None:
            if result.status != MotionStatus.SUCCESS:
                return
            # The lid is set down beside the pot, on a spot the robot does not choose: no longer believed on the pot.
            # Its map entry stays near the pot's place; the next detect there puts it exactly.
            for obj, fact in list(nav.kitchen.where.items()):
                if fact.value == pot and "lid" in obj:
                    nav.kitchen.forget(obj)

        self._robot.set_cover(_detection(entry), False, None)
        return nav.motion_tool_result(wait, f'uncover("{id}")', {"id": id}, on_done)

    def crack(self, id: str, wait: bool = True) -> ToolResult:
        nav = self._nav
        entry = nav.visible_entry(id)
        if isinstance(entry, ToolResult):
            return entry
        if nav.held is None:
            return ToolResult(False, MotionStatus.NOT_HOLDING, "Not holding an egg: pick_up the egg first, then align to the pan.")
        if nav.held["label"] != "egg":
            return ToolResult(False, MotionStatus.ALREADY_HOLDING,
                              f'Holding {nav.held["id"]}, not an egg: put it down and pick_up the egg.')
        held = nav.held

        def on_done(result: MotionResult) -> None:
            if result.status != MotionStatus.SUCCESS:
                if self._robot.get_held() is None:
                    nav.held = None  # let go of it; it shows up again in the next detect
                return
            nav.held = None
            nav.record_place(held["id"], entry)  # in the pan now (cracked: the kitchen says so)

        self._robot.crack_egg(_detection(entry))
        return nav.motion_tool_result(wait, f'crack("{id}")', {"id": id}, on_done)


    # -- abstract actions (environments/abstract_ops.py): the change is state only, nothing is rendered ---------

    def cut(self, id: str, style: str, wait: bool = True) -> ToolResult:
        entry = self._nav.visible_entry(id)
        if isinstance(entry, ToolResult):
            return entry
        self._robot.abstract_action("cut", _detection(entry), {"style": style})
        return self._nav.motion_tool_result(wait, f'cut("{id}", "{style}")', {"id": id, "style": style, "abstract": True})

    def add_ingredient(self, item: str, amount: float, unit: str, into: str, wait: bool = True) -> ToolResult:
        entry = self._nav.visible_entry(into)
        if isinstance(entry, ToolResult):
            return entry
        self._robot.abstract_action("add", _detection(entry), {"item": item, "amount": amount, "unit": unit})
        what = f'add_ingredient("{item}", {amount:g}, "{unit}", "{into}")'
        return self._nav.motion_tool_result(wait, what, {"item": item, "amount": amount, "unit": unit, "into": into,
                                                         "abstract": True})


    def drain(self, id: str, into: str | None = None, wait: bool = True) -> ToolResult:
        entry = self._nav.visible_entry(id)
        if isinstance(entry, ToolResult):
            return entry
        params = {}
        if into and into != id:
            dest = self._nav.visible_entry(into)
            if isinstance(dest, ToolResult):
                return dest
            d = _detection(dest)
            params = {"into_label": d.label, "into_position": list(map(float, d.position_world))}
        self._robot.abstract_action("drain", _detection(entry), params)
        what = f'drain("{id}", "{into}")' if params else f'drain("{id}")'
        return self._nav.motion_tool_result(wait, what, {"id": id, "into": into or None, "abstract": True})


class HandheldTools:
    """lower_into, lift_out, squeeze, release, pour: working the held tool or container."""

    def __init__(self, robot: RobotAPI, nav: NavTools):
        self._robot = robot
        self._nav = nav

    def lower_into(self, id: str, wait: bool = True) -> ToolResult:
        return self._use(LOWER_INTO, id, wait, lambda entry: self._nav.tool_use.update(lowered_into=entry.map_name or entry.id))

    def lift_out(self, wait: bool = True) -> ToolResult:
        return self._use(LIFT_OUT, None, wait, lambda _: self._nav.tool_use.update(lowered_into=None))

    def squeeze(self, wait: bool = True) -> ToolResult:
        def squeezed(_) -> None:
            nav = self._nav
            nav.tool_use.update(squeezing=True)
            # Whatever was in the tool was used up (the egg in the cracker): forget it.
            for obj, fact in list(nav.kitchen.where.items()):
                if fact.value == nav.held["id"]:
                    nav.kitchen.forget(obj)
                    nav._map.remove(obj)

        return self._use(SQUEEZE, None, wait, squeezed)

    def release(self, wait: bool = True) -> ToolResult:
        return self._use(RELEASE, None, wait, lambda _: self._nav.tool_use.update(squeezing=False))

    def stir(self, seconds: float, wait: bool = True) -> ToolResult:
        if seconds <= 0 or seconds > 300:
            return ToolResult(False, "invalid_arguments", "seconds must be between 0 and 300")
        return self._use(STIR, None, wait, lambda _: None, seconds)

    def pour(self, id: str, wait: bool = True) -> ToolResult:
        def poured(entry: DetectionEntry) -> None:
            nav = self._nav
            target = entry.map_name or entry.id
            for obj, fact in list(nav.kitchen.where.items()):
                if fact.value == nav.held["id"]:
                    nav.kitchen.put(obj, target, YOU, nav.now())

        return self._use(POUR_INTO, id, wait, poured)

    def _use(self, action: str, id: str | None, wait: bool, on_success, seconds: float | None = None) -> ToolResult:
        nav = self._nav
        if nav.held is None:
            return ToolResult(False, MotionStatus.NOT_HOLDING, "The gripper is not holding anything.")
        entry = None
        if id is not None:
            entry = nav.visible_entry(id)
            if isinstance(entry, ToolResult):
                return entry

        def on_done(result: MotionResult) -> None:
            if result.status == MotionStatus.SUCCESS:
                on_success(entry)

        self._robot.use_tool(action, _detection(entry) if entry is not None else None, seconds)
        what = f'{action}("{id}")' if id is not None else f"{action}({seconds:g})" if seconds else f"{action}()"
        return nav.motion_tool_result(wait, what, {"id": id} if id else {}, on_done)


def _detection(entry: DetectionEntry) -> Detection:
    return Detection(entry.label, entry.target_world, entry.confidence)
