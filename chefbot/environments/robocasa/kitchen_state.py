"""Ground truth of a RoboCasa kitchen as relations, a cook model, safety, and run time.

  RoboCasaKitchen   who holds what, what is on / in what, doors, burners and
                    appliances (toaster, oven, microwave), lids on pots, how
                    cooked the food is; safety (an empty lit burner is turned
                    off, burnt food is reported); a toaster pops after its cycle
  RoboCasaClock     run time = sim time + skipped idle time: waiting while the
                    robot is idle skips ahead without stepping physics (nothing is
                    moving; cooking is time-based)
  RoboCasaObserver  the relations as text, for the step checker and the run log

Same text format as the symbolic kitchen, so the judge, the success rules and
the run log work unchanged.
"""

from __future__ import annotations

import numpy as np

from chefbot import library
from chefbot.environments import abstract_ops
from chefbot.environments.robocasa import crack, lids
from chefbot.environments.robocasa.appliances import (appliance_on, burner_on, burner_position, burners,
                                                      powered_appliances, set_appliance, set_burner, show_toaster_lever)  # fmt: skip
from chefbot.environments.robocasa.detector import named_fixtures, scene_objects
from chefbot.environments.robocasa.env import TOOL_BIT, RoboCasaEnv
from chefbot.environments.robocasa.objects import object_points
from chefbot.environments.symbolic.world import Timing
from chefbot.interface.clock import Clock
from chefbot.interface.observer import Observation, Observer

# Kinds from the library (chefbot/libraries/<name>/kitchen_robocasa.yaml; --library or CHEFBOT_LIBRARY, default jack).
_KITCHEN = library.load().kitchen("robocasa")
COOKWARE = _KITCHEN.group("cookware")
CONTAINERS = _KITCHEN.group("containers")
FOOD = _KITCHEN.group("food")
OPENABLE = _KITCHEN.group("openable")
UTENSILS = _KITCHEN.group("utensils")  # stirred with, held
SPOILED = set(_KITCHEN.spoiled)
_UPDATE_EVERY = 0.5  # s of run time between cook / safety updates
_ON_BURNER = 0.12  # m (xy) from a burner's site: on it
_STACK_MARGIN = 0.01
_IN_SLOT = 0.02  # m: food whose bottom is this far below a toaster's top is down in a slot
_TOASTER_GRACE = 1.0  # s of heat past the cycle's end before it pops (the end itself reaches the last stage)
_LOOK_MATCH = 0.25  # m: check_doneness names the object of its label nearest the detection, within this


class RoboCasaKitchen:
    def __init__(self, env: RoboCasaEnv, actuator, timing: Timing | None = None):
        self.env = env
        self._actuator = actuator
        self.timing = timing or Timing.load()
        self.skipped = 0.0  # idle run time skipped without physics
        self.heat: dict[str, float] = {}
        self.stirred_hot: dict[str, float] = {}  # stirred while being heated (tossing, scrambling)
        self.whisked: dict[str, float] = {}  # cracked eggs: seconds beaten (whisk; a spoon at timing.spoon_rate)
        self.stage: dict[str, str] = {}
        self.events: list[str] = []
        self._reported: set[str] = set()
        self._burner_since: dict[str, float] = {}
        self._power_since: dict[str, float] = {}  # appliance map name -> run time it was turned on
        self._empty_since: dict[str, float] = {}
        self._last_on: dict[str, str] = {}  # burner -> the cookware last seen on it (named when it goes off empty)
        self._last = None
        self._rng = np.random.RandomState(1)
        # Abstract cut / measured add (environments/abstract_ops.py): only when the job has an `abstract:` section.
        self.abstract: abstract_ops.AbstractKitchen | None = getattr(env, "abstract", None)
        with env.lock:
            self._burners = burners(env)
            self._fixtures = named_fixtures(env)
            self._appliances = powered_appliances(env)
            objects = sorted(scene_objects(env))
        labels = [label for _, label, _ in objects]
        self.objects = []  # (name, label, body): names as the map's (label, numbered if repeated)
        seen: dict[str, int] = {}
        for sim, label, body in objects:
            seen[label] = seen.get(label, 0) + 1
            name = label if labels.count(label) == 1 else f"{label}_{seen[label]}"
            self.objects.append((name.replace(" ", "_"), label, body))
        # Utensils and cookware have an adaptive handle: a two-finger pinch on a
        # bare spoon handle twists and slips at the first push on the food, and a
        # pan swings nose-down about the pads under its own weight, so the gripper
        # locks onto them once closed (env.lockable). Cookware keeps its contacts.
        with env.lock:
            roots = {label: set() for label in UTENSILS | COOKWARE}
            for _, label, body in self.objects:
                if label in roots:
                    roots[label].add(int(env.model.body_rootid[body]))
            env.lockable |= set().union(*roots.values())
            env.keeps_contacts |= set().union(*(roots[label] for label in COOKWARE))
            # A locked utensil touches only the food (env.TOOL_BIT).
            for _, label, body in self.objects:
                if label in FOOD:
                    for geom in np.flatnonzero(env.model.body_rootid[env.model.geom_bodyid] == env.model.body_rootid[body]):
                        if env.model.geom_contype[geom] or env.model.geom_conaffinity[geom]:
                            env.model.geom_conaffinity[geom] |= TOOL_BIT

    # -- time -------------------------------------------------------------------

    def now(self) -> float:
        return float(self.env.data.time) + self.skipped

    def update(self, force: bool = False) -> None:
        """Bring cooking and safety up to now (heat over the time since the last update)."""
        now = self.now()
        if self._last is None:
            self._last = now
        dt = now - self._last
        if dt < _UPDATE_EVERY and not force:
            return
        self._last = now
        with self.env.lock:
            where = self.relations()
            lit = {b.name for b in self._burners if burner_on(self.env, b)}
            powered = self._powered()
            sources = {name: self._heat_source(name, label, where, lit, powered)
                       for name, label, _ in self.objects if label in FOOD}  # fmt: skip
        for burner in self._burners:
            if burner.name in lit:
                self._burner_since.setdefault(burner.name, now - dt)
            else:
                self._burner_since.pop(burner.name, None)
        for appliance in self._appliances:
            if appliance.name in powered:
                self._power_since.setdefault(appliance.name, now - dt)
            else:
                self._power_since.pop(appliance.name, None)
        covered = self.covered(where)
        names = {name: label for name, label, _ in self.objects}
        kinds = {name: self.cook_label(label, body) for name, label, body in self.objects}
        stirring = self._stirred_container(where)
        rate = self._beat_rate(where) if stirring else 0.0
        for name, label in names.items():
            source = sources.get(name)
            if rate and kinds[name] == "cracked egg" and where.get(name, ("", ""))[1] == stirring:
                self.whisked[name] = self.whisked.get(name, 0.0) + dt * rate
            if stirring and label in FOOD and where.get(name, ("", ""))[1] == stirring and source is not None:
                self.stirred_hot[name] = self.stirred_hot.get(name, 0.0) + dt
            if label in FOOD and source is not None:
                heat = dt
                if self._kind(source) == "toaster":  # no more than the rest of its cycle
                    elapsed = (now - dt) - self._power_since.get(source, now - dt)
                    heat = min(dt, max(0.0, self.timing.toaster_cycle + _TOASTER_GRACE - elapsed))
                elif where[name][1] in covered:
                    heat = dt * self.timing.covered_rate
                self.heat[name] = self.heat.get(name, 0.0) + heat
                stage = self.timing.stage(kinds[name], self.heat[name])
                if stage != self.stage.get(name, "raw"):
                    self.stage[name] = stage
                    if stage in SPOILED and name not in self._reported:
                        self._reported.add(name)
                        self.events.append(f"the {label} is {stage}")
        if self.abstract is not None:
            self.abstract.update(self._abstract_view(where, lit, powered, stirring, covered, now=now))
            self.events += self.abstract.events      # simulated stages ("the water in the pot is boiling") wake the agent
            self.abstract.events = []
        for appliance in self._appliances:
            since = self._power_since.get(appliance.name)
            if appliance.kind != "toaster" or since is None:
                continue
            if now - since > self.timing.toaster_cycle:
                with self.env.lock:
                    set_appliance(self.env, appliance.sim_name, False)
                self._power_since.pop(appliance.name, None)
                self.events.append(f"the {appliance.name} popped up (its {self.timing.toaster_cycle:.0f} s cycle ended)")
            else:
                with self.env.lock:
                    show_toaster_lever(self.env, appliance.sim_name)  # RoboCasa lets the lever up after its own cycle
        holders = {h for _, h in where.values()}
        last_on = self._last_on
        for name, (rel, h) in where.items():
            if rel == "on" and any(b.name == h for b in self._burners):
                last_on[h] = name
        for burner in self._burners:
            if burner.name not in lit or burner.name in holders:
                self._empty_since.pop(burner.name, None)
                continue
            # From the first update that saw it empty: one update can span a long
            # skipped wait, and a pan nudged by a spoon can read off for an instant.
            since = self._empty_since.setdefault(burner.name, now)
            if now - since >= self.timing.empty_burner_s:
                with self.env.lock:
                    set_burner(self.env, burner, False, self._rng)
                self._empty_since.pop(burner.name, None)
                gone = last_on.get(burner.name)
                rel, at = where.get(gone, ("", "")) if gone else ("", "")
                moved = f" (the {gone} that was on it is now {'held' if rel == 'held' else f'{rel} {at}'})" \
                    if gone and rel else ""
                self.events.append(
                    f"{burner.name} was on with nothing on it for {self.timing.empty_burner_s:.0f} s{moved}; "
                    "the robot turned it off"
                )

    def _abstract_view(self, where, lit, powered, stirring, covered, now: float | None = None) -> abstract_ops.View:
        """The kitchen as abstract_ops sees it: foods, where things are, cook stages, heating containers."""
        labels = {name: label for name, label, _ in self.objects}
        heat = lit | {p for p in powered if self._kind(p) != "toaster"}
        heating = {n for n, label in labels.items() if label in COOKWARE and where.get(n, ("", ""))[1] in heat}
        foods = {n: label for n, label in labels.items() if label in FOOD}
        return abstract_ops.View(foods, dict(where), dict(self.stage), heating, stirring, set(covered), labels, now)

    def abstract_do(self, action: str, target, params: dict) -> str:
        """Run an abstract action on the object `target` (a Detection) names: the nearest object of its label.
        Raises abstract_ops.AbstractError when it is refused."""
        if self.abstract is None:
            raise abstract_ops.AbstractError("unsupported", "this kitchen has no abstract actions (the job has no abstract: section)")
        self.update(force=True)
        env = self.env
        position = np.asarray(target.position_world, dtype=float)
        with env.lock:
            where = self.relations()
            lit = {b.name for b in self._burners if burner_on(env, b)}
            powered = self._powered()
            best, name = _LOOK_MATCH, None
            for n, label, body in self.objects:
                if label != target.label:
                    continue
                pts = object_points(env, body)
                d = float(np.linalg.norm((pts.min(axis=0) + pts.max(axis=0)) / 2 - position)) if len(pts) else np.inf
                if d <= best:
                    best, name = d, n
        if name is None:
            raise abstract_ops.AbstractError("not_visible", f"no {target.label} where it was seen")
        view = self._abstract_view(where, lit, powered, None, self.covered(where))
        if action == "cut":
            return self.abstract.cut(name, params.get("style", ""), view, self.now())
        if action == "add":
            return self.abstract.add(params.get("item", ""), params.get("amount"), params.get("unit", ""), name, view,
                                     self.now())
        if action == "drain":   # target: the container drained; params: the destination's label and position
            if not params.get("into_label"):                  # lift it out of the water and hold it over the pot
                return self.abstract.drain(name, None, view, self.now())
            into = self._nearest(params.get("into_label", ""), params.get("into_position"))
            if into is None:
                raise abstract_ops.AbstractError("not_visible", f"no {params.get('into_label')} where it was seen")
            return self.abstract.drain(name, into, view, self.now())
        raise abstract_ops.AbstractError("unsupported", f"no abstract action {action!r}")

    def _nearest(self, label: str, position) -> str | None:
        """The object of `label` closest to `position` (within the look-match distance), or None."""
        if position is None:
            return None
        p = np.asarray(position, dtype=float)
        best, name = _LOOK_MATCH, None
        with self.env.lock:
            for n, lab, body in self.objects:
                if lab != label:
                    continue
                pts = object_points(self.env, body)
                d = float(np.linalg.norm((pts.min(axis=0) + pts.max(axis=0)) / 2 - p)) if len(pts) else np.inf
                if d <= best:
                    best, name = d, n
        return name

    def _stirred_container(self, where: dict) -> str | None:
        """The container a held utensil is moving in right now, if any."""
        env = self.env
        with env.lock:
            if float(np.abs(env.get_state().arm_qd).max()) < 0.05:
                return None  # the arm is still: not stirring
            held = [(n, label, body) for n, label, body in self.objects if where.get(n, ("",))[0] == "held"]
            utensil = next(((n, body) for n, label, body in held if label in UTENSILS), None)
            if utensil is None:
                return None
            # Any part of it down in the container (a spoon held across its middle
            # tilts in the grip: its lowest point can be outside, over the rim).
            spoon = object_points(env, utensil[1])
            for name, label, body in self.objects:
                if label not in CONTAINERS or where.get(name, ("",))[0] == "held":
                    continue
                pts = object_points(env, body)
                lo, hi = pts.min(axis=0), pts.max(axis=0)
                # Down to the rim, or to the top of the food piled in it (in it, or on what is in it).
                top = hi[2]
                for other, _, b in self.objects:
                    if other == name or other == utensil[0]:
                        continue
                    o = object_points(env, b)
                    middle = (o.min(axis=0) + o.max(axis=0)) / 2
                    if np.all(middle[:2] >= lo[:2]) and np.all(middle[:2] <= hi[:2]) and o[:, 2].min() >= lo[2] - 0.01:
                        top = max(top, float(o[:, 2].max()))
                inside = np.all((spoon[:, :2] >= lo[:2]) & (spoon[:, :2] <= hi[:2]), axis=1)
                inside &= (spoon[:, 2] >= lo[2] - 0.01) & (spoon[:, 2] <= top + 0.03)
                if inside.any():
                    return name
        return None

    def _beat_rate(self, where: dict) -> float:
        """How fast the held utensil beats eggs: 1 for a whisk, timing.spoon_rate for anything else."""
        held = next((label for n, label, _ in self.objects if where.get(n, ("",))[0] == "held" and label in UTENSILS), None)
        return 1.0 if held == "whisk" else self.timing.spoon_rate

    def _powered(self) -> set[str]:
        """Map names of the appliances that are on (an oven with its door open does not heat). Call with env.lock held."""
        out = set()
        for appliance in self._appliances:
            if not appliance_on(self.env, appliance.sim_name):
                continue
            fixture = self.env.suite.fixtures[appliance.sim_name]
            if appliance.kind == "oven":
                door = fixture._joint_names["door"]
                if float(fixture.get_joint_state(self.env.suite, [door])[door]) > 0.1:
                    continue
            out.add(appliance.name)
        return out

    def _kind(self, place: str | None) -> str | None:
        return next((a.kind for a in self._appliances if a.name == place), None)

    def _heat_source(self, name: str, label: str, where: dict, lit: set[str], powered: set[str]) -> str | None:
        """What heats this food now: a lit burner under its cookware, or an appliance that is on (the toaster it is down
        in, the oven or microwave it, or its cookware, is in). None: nothing. Call with env.lock held."""
        relation = where.get(name)
        if relation is None:
            return None
        holder = relation[1]
        if holder in powered:
            if self._kind(holder) == "toaster":
                top = next(f.box.top for f in self._fixtures if f.name == holder)
                body = next(b for n, _, b in self.objects if n == name)
                return holder if float(object_points(self.env, body)[:, 2].min()) < top - _IN_SLOT else None
            return holder
        holder_label = next((label for n, label, _ in self.objects if n == holder), None)
        if holder_label in COOKWARE:
            under = where.get(holder)
            if under is not None and (under[1] in lit or (under[1] in powered and self._kind(under[1]) != "toaster")):
                return under[1]
        return None

    def covered(self, where: dict) -> dict[str, str]:
        """Cookware with a lid on it -> the lid."""
        labels = {n: label for n, label, _ in self.objects}
        return {holder: name for name, (relation, holder) in where.items()
                if lids.is_lid(labels.get(name, "")) and relation == "on" and labels.get(holder) in COOKWARE}  # fmt: skip

    def cook_label(self, label: str, body: int) -> str:
        """The kind whose cook stages apply: an egg cracked into a pan (crack.py) cooks as a cracked egg."""
        if label == crack.EGG and crack.is_cracked(self.env, body) and "cracked egg" in self.timing.cooking:
            return "cracked egg"
        return label

    def doneness(self, target) -> list[dict]:
        """What check_doneness sees looking into `target` (a Detection of a pan, pot, bowl or appliance): each food in
        it (or in the cookware in it) with its cook stage and the stages it goes through."""
        self.update(force=True)
        env = self.env
        position = np.asarray(target.position_world, dtype=float)
        with env.lock:
            where = self.relations()
            holder, best = None, _LOOK_MATCH
            for name, label, body in self.objects:
                if label != target.label:
                    continue
                pts = object_points(env, body)
                distance = float(np.linalg.norm((pts.min(axis=0) + pts.max(axis=0)) / 2 - position)) if len(pts) else np.inf
                if distance <= best:
                    holder, best = name, distance
            if holder is None:
                fixtures = [f for f in self._fixtures if f.label == target.label]
                inside = [f for f in fixtures if f.box.contains_xy(position[0], position[1])]
                nearest = min(fixtures, key=lambda f: float(np.linalg.norm(f.box.center - position)), default=None)
                holder = (inside[0] if inside else nearest).name if (inside or nearest) else None
        if holder is None:
            return []
        within = {holder} | {n for n, (_, h) in where.items() if h == holder}
        out = []
        for name, label, body in self.objects:
            if label in FOOD and where.get(name, ("", ""))[1] in within:
                kind = self.cook_label(label, body)
                stages = ["raw", *(stage for stage, _ in self.timing.cooking.get(kind, self.timing.cooking["default"]))]
                out.append({"label": kind, "stage": self.stage.get(name, "raw"), "stages": stages})
        if self.abstract is not None:   # ABSTRACT contents (pantry items, the pot's water) and their simulated stages
            for box in sorted(within):
                out += self.abstract.look_into(box)
        return out

    def safety(self, now: float) -> list[tuple[str, dict]]:
        """EventBus safety monitor."""
        self.update()
        events, self.events = self.events, []
        return [(message, {"source": "robot"}) for message in events]

    # -- relations --------------------------------------------------------------

    def relations(self) -> dict[str, tuple[str, str]]:
        """object name -> ("held", "") | ("on" | "inside", holder name). Call with env.lock held."""
        env = self.env
        held = env.grasped_bodies()
        boxes = {}
        for name, label, body in self.objects:
            pts = object_points(env, body)
            if len(pts):
                boxes[name] = (label, int(env.model.body_rootid[body]), pts.min(axis=0), pts.max(axis=0))
        out: dict[str, tuple[str, str]] = {}
        bodies = {name: body for name, _, body in self.objects}
        for name, (label, root, lo, hi) in boxes.items():
            if root in held:
                out[name] = ("held", "")
                continue
            if lids.is_lid(label):  # a lid rests on the pot it covers (its box may be as big as the pot's)
                pot = next((other for other, (olabel, oroot, _, _) in boxes.items() if olabel in COOKWARE
                            and oroot not in held and lids.lid_on(env, bodies[name], bodies[other])), None)  # fmt: skip
                if pot is not None:
                    out[name] = ("on", pot)
                    continue
            center = (lo[:2] + hi[:2]) / 2
            under = [
                (other, olabel) for other, (olabel, oroot, olo, ohi) in boxes.items()
                if other != name and oroot not in held
                and np.all(center >= olo[:2] - _STACK_MARGIN) and np.all(center <= ohi[:2] + _STACK_MARGIN)
                # its bottom no higher than ours (a sausage lies about as low as the pan's base),
                # its top above our bottom (we are in it or on it), and it is the bigger of the two
                and olo[2] <= lo[2] + 0.005 and ohi[2] > lo[2] - 0.03
                and np.prod(ohi[:2] - olo[:2]) > np.prod(hi[:2] - lo[:2])
            ]  # fmt: skip
            if under:
                # In a container wins (a tomato leaning on the corn in the pan is in the pan), then the highest.
                other, olabel = max(under, key=lambda o: (o[1] in CONTAINERS, boxes[o[0]][3][2]))
                out[name] = ("inside" if olabel in CONTAINERS else "on", other)
                continue
            burner = next((b for b in self._burners
                           if np.linalg.norm(burner_position(env, b)[:2] - center) <= _ON_BURNER
                           and abs(burner_position(env, b)[2] - lo[2]) <= 0.08), None)  # fmt: skip
            if burner is not None:
                out[name] = ("on", burner.name)
                continue
            # The fixture under it; of fixtures stacked one above another (a microwave over an oven), the one whose
            # height range holds its bottom.
            under_xy = [f for f in self._fixtures if f.box.contains_xy(center[0], center[1])]
            level = [f for f in under_xy if f.box.origin[2] - 0.05 <= lo[2] <= f.box.top + 0.05]
            fixture = (level or under_xy or [None])[0]
            if fixture is not None:
                out[name] = ("inside" if fixture.label in CONTAINERS else "on", fixture.name)
            else:
                out[name] = ("on", "the floor")
        return out

    def describe(self) -> str:
        self.update(force=True)
        env, now = self.env, self.now()
        with env.lock:
            where = self.relations()
            lit = {b.name for b in self._burners if burner_on(env, b)}
            powered = {a.name for a in self._appliances if appliance_on(env, a.sim_name)}
            doors = {}
            if self._actuator is not None:
                from chefbot.interface.types import Detection

                for f in self._fixtures:
                    if f.label in OPENABLE:
                        state = self._actuator.get_state(Detection(f.label, f.box.center))
                        if state in ("open", "closed"):
                            doors[f.name] = state
        held = [n for n, (rel, _) in where.items() if rel == "held"]
        lines = [f"held: {held[0] if held else 'nothing'}"]
        for name in sorted(where):
            relation, holder = where[name]
            lines.append(f"{name}: held" if relation == "held" else f"{name}: {relation} {holder}")
        for burner in self._burners:
            if burner.name in lit:
                lines.append(f"{burner.name}: on (for {_clock(now - self._burner_since.get(burner.name, now))})")
            else:
                lines.append(f"{burner.name}: off")
        for appliance in self._appliances:
            if appliance.name in powered:
                since = self._power_since.get(appliance.name, now)
                lines.append(f"{appliance.name}: on (for {_clock(now - since)})")
            else:
                lines.append(f"{appliance.name}: off")
        lines += [f"{name}: {state}" for name, state in doors.items()]
        covered = self.covered(where)
        if any(lids.is_lid(label) for _, label, _ in self.objects):
            for name, label, _ in self.objects:
                if label in COOKWARE:
                    lines.append(f"{name}: covered by {covered[name]}" if name in covered else f"{name}: uncovered")
        for name, label, body in self.objects:
            if label in FOOD:
                cracked = self.cook_label(label, body) == "cracked egg"
                if cracked:  # as the symbolic kitchen says it
                    lines.append(f"{name}: cracked (out of its shell)")
                    whisked = self.whisked.get(name, 0.0)
                    beaten = "beaten" if whisked >= self.timing.beaten_after else "not beaten"
                    lines.append(f"{name}: {beaten} ({_clock(whisked)} whisked)")
                stage = self.stage.get(name, "raw")
                lines.append(f"{name}: cook state = {stage} ({_clock(self.heat.get(name, 0.0))} of heat)")
                if self.heat.get(name, 0.0) > 0:
                    stirred = self.stirred_hot.get(name, 0.0)
                    if cracked:
                        texture = "scrambled" if stirred >= self.timing.scrambled_after else "set in one piece, not scrambled"
                    else:
                        texture = "stir-fried" if stirred >= self.timing.scrambled_after else "not stirred while cooking"
                    lines.append(f"{name}: {texture} ({_clock(stirred)} stirred while cooking)")
        if self.abstract is not None:
            with env.lock:
                powered_now = self._powered()
            lines += self.abstract.facts(self._abstract_view(where, lit, powered_now, None, covered))
        return "\n".join(lines)


class RoboCasaClock(Clock):
    """Run time; waiting while nothing moves skips ahead (no physics needed)."""

    def __init__(self, kitchen: RoboCasaKitchen):
        self._kitchen = kitchen

    def now(self) -> float:
        self._kitchen.update()
        return self._kitchen.now()

    def sleep(self, seconds: float) -> None:
        # Called only while the robot is idle (TimeTools): skip, then let cooking catch up.
        self._kitchen.skipped += max(0.0, float(seconds))
        self._kitchen.update(force=True)


class RoboCasaObserver(Observer):
    def __init__(self, kitchen: RoboCasaKitchen):
        self._kitchen = kitchen

    def observe(self) -> Observation:
        return Observation(text=self._kitchen.describe())


def _clock(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"
