"""A RoboCasa job in another scene: another layout and style, its objects on the same semantic surfaces (the counter by
the stove), optional distractor objects, optional hidden ingredient (inside the fridge or a cabinet).

The variant is a job file of its own (written into the batch), so run_agent, explore_sim and the map cache take it as
they take any job: run_agent reads layout and style from its `robocasa:` section and passes --seed to RoboCasa. Its
`name` says what differs from the job, because envs.robocasa caches the scene's map by name, layout and style: a
seed other than 0 is in it too (RoboCasa's seed moves the countertop appliances, a dry run found).
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
JOBS = REPO / "chefbot" / "jobs"

# RoboCasa's own split: layouts and styles 1-10 are its test set, 11-60 its training set.
TEST_IDS = tuple(range(1, 11))
TRAIN_IDS = tuple(range(11, 61))

# Not ingredients: what a recipe cooks with or serves on (the hidden variant hides an ingredient, never these).
COOKWARE = {"pan", "pot", "plate", "bowl", "wooden_spoon", "spatula", "ladle", "tongs", "cutting_board", "knife", "cup",
            "mug", "kettle", "colander", "whisk", "fork", "spoon"}  # fmt: skip

# Distractors: pinned models (the map cache and the seed's scene stay in step), none a recipe here uses, each in
# RoboCasa's registry (avocado_0, potato_0 and mug_0 are folders it leaves out: the scene would not build).
DISTRACTORS = (
    ("apple", "apple/apple_0"), ("lemon", "lemon/lemon_0"), ("lime", "lime/lime_0"), ("orange", "orange/orange_0"),
    ("bell_pepper", "bell_pepper/bell_pepper_0"), ("onion", "onion/onion_0"), ("kiwi", "kiwi/kiwi_0"),
    ("can", "can/can_0"), ("sponge", "sponge/sponge_0"), ("garlic", "garlic/garlic_0"),
)  # fmt: skip


def split_of(layout: int) -> str:
    """RoboCasa's split for a layout or style id: test (1-10) or train (11-60)."""
    return "test" if layout in TEST_IDS else "train"


@dataclass(frozen=True)
class Scene:
    """Where a job runs. None: the job's own layout / style. placement: native (the job's spawn as written), near_stove
    (counter objects on the counter closest to the stove), auto (native in the job's own kitchen, near_stove elsewhere).
    hidden: fridge | cabinet (the first ingredient starts inside it), hidden_object: which one."""

    layout: int | None = None
    style: int | None = None
    distractors: int = 0
    hidden: str | None = None
    hidden_object: str | None = None
    placement: str = "auto"
    tags: tuple = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, d: dict | int) -> "Scene":
        if isinstance(d, int):
            return cls(layout=d, style=d)
        d = dict(d)
        if "layout" in d and "style" not in d:
            d["style"] = d["layout"]
        known = {k: d.pop(k) for k in list(d) if k in cls.__dataclass_fields__}
        if d:
            raise ValueError(f"unknown scene keys {sorted(d)} (known: {sorted(cls.__dataclass_fields__)})")
        if known.get("hidden") not in (None, "fridge", "cabinet"):
            raise ValueError(f"hidden must be fridge or cabinet, not {known['hidden']!r}")
        if known.get("placement", "auto") not in ("auto", "native", "near_stove"):
            raise ValueError(f"placement must be auto, native or near_stove, not {known['placement']!r}")
        known["tags"] = tuple(known.get("tags") or ())
        return cls(**known)


def load_job(job: str | Path) -> tuple[str, dict]:
    """(name, the job file's content) for a job name in chefbot/jobs or a path."""
    from chefbot.environments.symbolic.scenario import load_yaml

    path = Path(job) if str(job).endswith((".yaml", ".yml")) else JOBS / f"{job}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no job {job} ({path})")
    task = load_yaml(path)
    return task.get("name", path.stem), task


def make_variant(job: str | Path, scene: Scene, seed: int = 0, max_cost: float | None = None) -> tuple[str, dict, dict]:
    """(variant name, its job file content, what changed) for `job` in `scene`. seed picks the distractors.
    max_cost lowers the job's own `limits.max_llm_cost_usd` (a job's limit outranks run_agent's --max-cost)."""
    name, task = load_job(job)
    if not task.get("robocasa"):
        raise ValueError(f"{name} has no robocasa: section")
    task = copy.deepcopy(task)
    rc = task["robocasa"]
    native = (int(rc.get("layout", 1)), int(rc.get("style", rc.get("layout", 1))))
    layout = scene.layout if scene.layout is not None else native[0]
    style = scene.style if scene.style is not None else native[1]
    near = scene.placement == "near_stove" or (scene.placement == "auto" and (layout, style) != native)
    objects = [dict(o) for o in rc.get("objects") or []]
    tags, changed = [], {"layout": layout, "style": style, "native": list(native), "near_stove": near}
    if near:
        tags.append("near")
        for o in objects:
            if o.get("surface") == "counter" and "near" not in o:
                o["near"] = "stove"
    if scene.hidden:
        foods = [o for o in objects if o["category"] not in COOKWARE]
        pick = next((o for o in foods if o["category"] == scene.hidden_object), None) if scene.hidden_object else (foods[0] if foods else None)
        if pick is None:
            raise ValueError(f"{name}: no ingredient {scene.hidden_object or ''} to hide")
        pick.pop("surface", None)
        pick.pop("near", None)
        pick["inside"] = scene.hidden
        tags.append(f"in{scene.hidden}-{pick['category']}")
        changed["hidden"] = {"object": pick["category"], "inside": scene.hidden}
    if scene.distractors:
        used = {o["category"] for o in objects}
        pool = [d for d in DISTRACTORS if d[0] not in used]
        chosen = random.Random(f"{name}:{seed}").sample(pool, min(scene.distractors, len(pool)))
        for category, model in chosen:
            objects.append({"category": category, "model": model, "surface": "counter", **({"near": "stove"} if near else {})})
        tags.append(f"d{len(chosen)}")
        changed["distractors"] = [c for c, _ in chosen]
    if seed:  # RoboCasa's seed moves the countertop appliances (a toaster by 20 cm): the map is cached per seed too
        tags.append(f"r{seed}")
    rc.update(layout=layout, style=style, objects=objects)
    if max_cost is not None:
        limits = dict(task.get("limits") or {})
        limits["max_llm_cost_usd"] = min(float(limits.get("max_llm_cost_usd", max_cost)), float(max_cost))
        task["limits"] = limits
    variant = name if not tags else f"{name}__{'_'.join(tags)}"
    task["name"] = variant
    task["bench"] = {"job": name, "seed": seed, **changed}
    return variant, task, changed


def write_variant(job: str | Path, scene: Scene, out_dir: Path, seed: int = 0, max_cost: float | None = None) -> tuple[str, Path, dict]:
    """make_variant, written to out_dir/<variant>.yaml: (variant name, path, what changed)."""
    variant, task, changed = make_variant(job, scene, seed, max_cost)
    out_dir.mkdir(parents=True, exist_ok=True)
    # The layout is part of the file name too: one variant name can be several kitchens.
    path = out_dir / f"{variant}_l{changed['layout']:03d}s{changed['style']:03d}.yaml"
    path.write_text(yaml.safe_dump(task, sort_keys=False, allow_unicode=True, width=120))
    return variant, path, changed


def map_dir_for(variant: str, layout: int, style: int) -> Path:
    """Where envs.robocasa caches this scene's map (keep in step with scripts/envs.py)."""
    return REPO / "runs" / "maps" / f"{variant}_layout{layout:03d}_style{style:03d}"
