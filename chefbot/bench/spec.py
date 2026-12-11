"""The benchmark spec: recipes x scenes x seeds x conditions, and its expansion into runs.

    name: smoke
    recipes: [fried_sausage, stir_fry]          # job names in chefbot/jobs (new jobs plug in by name)
    scenes:                                     # variants.Scene: layout, style, distractors, hidden, placement, tags
      - {layout: 2, style: 2}
      - {layout: 5, style: 5, hidden: fridge}
    seeds: [0, 1]                               # run_agent --seed (RoboCasa's seed, the noise, the distractors)
    conditions:                                 # name -> what changes in the run
      given_map: {}                             #   the env's true map (run_agent's default)
      explore:   {map: explore}                 #   explore_sim first (free, scripted), its kitchen.yaml as --memory
      blind:     {map: fixtures_only}           #   the map without its objects, as --memory
      lessons:   {flags: [--lessons, path/to/lessons.yaml]}   # any run_agent flags ({run} is the run's folder)
    plan_from: prompt                           # job | prompt (default prompt; a job with no steps: always prompt)
    noise: off                                  # run_agent --noise
    per_run_cost: 1.5                           # USD: run_agent --max-cost, and the job's own limit lowered to it
    max_total_cost: 10                          # USD: no run starts unless what is spent plus every run in flight at
                                                #   its cap plus its own cap fits under this
    parallel: 2                                 # runs at once
    pass_k: [1, 2]                              # pass^k in the report
    exclude: [{recipe: mixed_grill, layout: 5}, {condition: explore, hidden: null}]   # combinations to leave out
                                                #   (keys: recipe, layout, style, hidden, distractors, condition)
    history: [../../ChefBot/runs]               # past runs for the cost estimate besides this repo's runs/ (relative to
                                                #   the repo; folders that are not there are left out)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from chefbot.bench.variants import REPO, Scene, load_job, split_of

MAP_MODES = ("given", "explore", "fixtures_only")


def _history(paths) -> list[Path]:
    """The past-run folders that exist, relative to the repo, each once (runs/ is always looked at)."""
    out = []
    for h in paths:
        p = (Path(h) if Path(h).is_absolute() else REPO / h).resolve()
        if p.exists() and p != (REPO / "runs").resolve() and p not in out:
            out.append(p)
    return out


@dataclass(frozen=True)
class Condition:
    name: str
    flags: tuple = ()
    map: str = "given"
    plan_from: str | None = None

    @classmethod
    def from_dict(cls, name: str, d: dict | None) -> "Condition":
        d = dict(d or {})
        mode = d.pop("map", "given")
        if mode not in MAP_MODES:
            raise ValueError(f"condition {name}: map must be one of {MAP_MODES}, not {mode!r}")
        flags = tuple(str(f) for f in d.pop("flags", ()) or ())
        plan_from = d.pop("plan_from", None)
        if d:
            raise ValueError(f"condition {name}: unknown keys {sorted(d)}")
        return cls(name, flags, mode, plan_from)


@dataclass(frozen=True)
class RunItem:
    recipe: str
    scene: Scene
    seed: int
    condition: Condition

    @property
    def scene_key(self) -> str:
        s = self.scene
        parts = [f"l{s.layout if s.layout is not None else 'job'}", f"s{s.style if s.style is not None else 'job'}"]
        parts += [f"d{s.distractors}"] if s.distractors else []
        parts += [f"in{s.hidden}"] if s.hidden else []
        parts += [s.placement] if s.placement != "auto" else []
        return "-".join(map(str, parts))

    @property
    def id(self) -> str:
        return f"{self.recipe}__{self.scene_key}__{self.condition.name}__s{self.seed}"


@dataclass
class Spec:
    name: str
    recipes: list[str]
    scenes: list[Scene]
    seeds: list[int]
    conditions: list[Condition]
    plan_from: str = "prompt"
    noise: str = "off"
    per_run_cost: float = 1.5
    max_total_cost: float = 10.0
    parallel: int = 2
    pass_k: list[int] = field(default_factory=lambda: [1])
    exclude: list[dict] = field(default_factory=list)
    history: list[Path] = field(default_factory=list)
    env: str = "robocasa"
    source: Path | None = None

    @classmethod
    def load(cls, path: Path) -> "Spec":
        return cls.from_dict(yaml.safe_load(Path(path).read_text()), source=Path(path))

    @classmethod
    def from_dict(cls, d: dict, source: Path | None = None) -> "Spec":
        d = dict(d)
        conds = d.pop("conditions", None) or {"given_map": {}}
        if isinstance(conds, list):
            conds = {c: {} for c in conds}
        spec = cls(
            name=d.pop("name", source.stem if source else "bench"),
            recipes=list(d.pop("recipes")),
            scenes=[Scene.from_dict(s) for s in d.pop("scenes", None) or [{}]],
            seeds=[int(s) for s in d.pop("seeds", [0])],
            conditions=[Condition.from_dict(n, c) for n, c in conds.items()],
            plan_from=d.pop("plan_from", "prompt"),
            noise=d.pop("noise", "off"),
            per_run_cost=float(d.pop("per_run_cost", 1.5)),
            max_total_cost=float(d.pop("max_total_cost", 10.0)),
            parallel=int(d.pop("parallel", 2)),
            pass_k=[int(k) for k in d.pop("pass_k", [1])],
            exclude=list(d.pop("exclude", None) or []),
            history=_history(d.pop("history", None) or []),
            env=d.pop("env", "robocasa"),
            source=source,
        )  # fmt: skip
        if d:
            raise ValueError(f"unknown spec keys {sorted(d)}")
        for r in spec.recipes:
            name, task = load_job(r)  # fails here, before anything runs, on a job that isn't there
            if spec.env == "robocasa" and not task.get("robocasa"):
                raise ValueError(f"recipe {r} has no robocasa: section")
        return spec

    def items(self) -> list[RunItem]:
        out = []
        for recipe in self.recipes:
            for scene in self.scenes:
                for cond in self.conditions:
                    if self._excluded(recipe, scene, cond.name):
                        continue
                    for seed in self.seeds:
                        out.append(RunItem(recipe, scene, seed, cond))
        return out

    def _excluded(self, recipe: str, scene: Scene, condition: str) -> bool:
        for rule in self.exclude:
            here = {"recipe": recipe, "layout": scene.layout, "style": scene.style, "hidden": scene.hidden,
                    "distractors": scene.distractors, "condition": condition}  # fmt: skip
            if all(here.get(k) == v for k, v in rule.items()):
                return True
        return False

    def plan_from_for(self, item: RunItem) -> str:
        """The condition's, else the spec's; a job with no hand-written steps always plans from its prompt."""
        mode = item.condition.plan_from or self.plan_from
        if mode == "job" and not load_job(item.recipe)[1].get("steps"):
            return "prompt"
        return mode

    def describe(self) -> str:
        items = self.items()
        splits = sorted({f"layout {s.layout} ({split_of(s.layout)})" for s in self.scenes if s.layout is not None})
        return (f"{self.name}: {len(self.recipes)} recipes x {len(self.scenes)} scenes x {len(self.seeds)} seeds x "
                f"{len(self.conditions)} conditions = {len(items)} runs; {', '.join(splits)}")  # fmt: skip
