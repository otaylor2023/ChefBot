"""Capability profiles (who cooks: a person, the simulated agent, the real robot) and the operations a step needs.

Profiles live in ../skills/*.yaml (the same files recipe_ir.actions.feasibility reads). profile_from_agent_config
exports a read-only profile from a ChefBot agent.yaml through the reviewed operation_map.yaml: it reads YAML only,
never imports chefbot/ or starts anything.

cue_operations is the deterministic pre-screen used when no LLM extraction ran: recipe verbs found in a source
sentence. A sentence with no recognised operation stays an open question (capability unknown under a robot
profile), never silently "supported".
"""
from __future__ import annotations
import re
from pathlib import Path
import yaml
from .contracts import CapabilityProfile, Operation

HERE = Path(__file__).resolve().parent
SKILLS_DIR = HERE.parent / "skills"
RULES = HERE / "rules"

# recipe verb -> (pattern, style) list; first match per verb wins for its style. Patterns run on one sentence.
CUES: dict[str, list[tuple[str, str | None]]] = {
    "preheat": [(r"\bpre-?heat\w*\b", None)],
    "heat": [(r"\bheat\b(?! oven)", None), (r"\bover (?:low|medium|medium-high|medium-low|high) heat\b", None),
             (r"\bbring\b.{0,40}\b(?:boil|simmer)\b", None), (r"\bwarm (?:the|a) (?:pan|skillet|oil|pot)\b", None)],
    "turn_off": [(r"\bremove\b.{0,30}\bfrom (?:the )?heat\b", None), (r"\bturn (?:\w+ ){0,3}?off\b", None),
                 (r"\boff the heat\b", None)],
    "crack": [(r"\bcrack\w*\b", None)],
    "cut": [(r"\bdice[ds]?\b|\bdicing\b", "dice"), (r"\bchop\w*\b", "chop"), (r"\bmince[ds]?\b", "mince"),
            (r"\bslice[ds]?\b|\bslicing\b", "slice"), (r"\bjulienne\w*\b", "julienne"), (r"\bcube[ds]?\b", "cube"),
            (r"\bhalve[ds]?\b", "halve"), (r"\bquarter(?:ed|s)?\b", "quarter"), (r"\bgrate[ds]?\b", "grate"),
            (r"\bshred\w*\b", "shred"), (r"\bcut\b", None), (r"\bpeel\w*\b", "peel"), (r"\btrim\w*\b", "trim")],
    "beat": [(r"\bbeat(?:en|ing)?\b", None)],
    "mix": [(r"\bwhisk\w*\b", "whisk"), (r"\bstir\b(?![- ]fry)|\bstirr\w*\b", "stir"), (r"\bmix\w*\b", None),
            (r"\bcombine\w*\b", None), (r"\btoss\w*\b", "toss"), (r"\bfold\w*\b", "fold")],
    "blend": [(r"\bblend\w*\b|\bpur[eé]e\w*\b|\bfood processor\b|\bpulse\b", None)],
    "knead": [(r"\bknead\w*\b", None)],
    "shape": [(r"\bshape\w*\b|\bform\b.{0,20}\b(?:balls?|patties|logs?)\b|\broll (?:out|into)\b", None)],
    "measure": [(r"\bmeasure\w*\b|\bweigh\w*\b", None)],
    "season": [(r"\bseason\w*\b|\bsalt and pepper to taste\b|\bto taste\b", None)],
    "melt": [(r"\bmelt\w*\b", None)],
    "cook": [(r"\bscrambl\w*\b", "scramble"), (r"\bstir[- ]fr\w*\b", "stir_fry"), (r"\bsaut[eé]\w*\b", "saute"),
             (r"\bfr(?:y|ied|ying)\b", "fry"), (r"\bsimmer\w*\b", "simmer"), (r"\bboil\w*\b", "boil"),
             (r"\bsear\w*\b", "sear"), (r"\bbrown\w*\b", "brown"), (r"\btoast\w*\b", "toast"),
             (r"\bsteam\w*\b", "steam"), (r"\bpoach\w*\b", "poach"), (r"\bcook\w*\b", None),
             (r"\buntil (?:set|golden|cooked|tender|translucent|soft|wilted|browned|crisp)\b", None)],
    "bake": [(r"\bbake[sd]?\b|\bbaking\b", None), (r"\broast\w*\b", "roast"), (r"\bbroil\w*\b", "broil")],
    "cool": [(r"\bcool\w*\b|\bchill\w*\b|\brefrigerat\w*\b", None)],
    "wait": [(r"\blet (?:it |them |the \w+ )?(?:stand|sit|rest)\b|\brest\b|\bmarinate\w*\b|\bsoak\w*\b", None)],
    "drain": [(r"\bdrain\w*\b|\bstrain\w*\b|\blift (?:the )?(?:sieve|strainer|colander)\b", None)],
    "garnish": [(r"\bgarnish\w*\b|\btop with\b|\bsprinkle\w*\b", None)],
    "prepare_container": [(r"\bgrease\w*\b|\bline (?:a|the)\b", None)],
    "cover": [(r"\bcover\b(?:ed)?", None)],
    "uncover": [(r"\buncover\w*\b|\bremove the lid\b", None)],
    "transfer": [(r"\badd\w*\b", "add"), (r"\bpour\w*\b", "pour"), (r"\btransfer\w*\b", None),
                 (r"\bplace\w*\b", "place"), (r"\bput\b", "place"), (r"\bspoon\b(?! of)", "spoon"),
                 (r"\bdivide\w*\b", "divide"), (r"\breturn\w*\b", None), (r"\bspread\w*\b", "spread")],
}
_COMPILED = {v: [(re.compile(p, re.I), st) for p, st in pats] for v, pats in CUES.items()}
NON_ACTION = re.compile(r"^\s*(?:serve|enjoy|store|leftovers|note|tip)\b", re.I)


def cue_operations(sentence: str) -> tuple[list[str], dict[str, str]]:
    """Recipe verbs a source sentence asks for, and the style found for each."""
    ops, styles = [], {}
    for verb, pats in _COMPILED.items():
        for rx, style in pats:
            if rx.search(sentence):
                ops.append(verb)
                if style:
                    styles[verb] = style
                break
    # "whisk the eggs" alone is beating one material; leave it as mix/whisk (verbs.yaml: whisking 2+ things is mix)
    return ops, styles


def is_non_action(sentence: str) -> bool:
    return bool(NON_ACTION.match(sentence))


# ------------------------------------------------------------------ profiles
def load_profile(name_or_path: str) -> CapabilityProfile:
    p = Path(name_or_path)
    if not p.suffix:
        p = SKILLS_DIR / f"{name_or_path}.yaml"
    raw = yaml.safe_load(p.read_text())
    env = raw.get("environment") or ("simulation" if "sim" in raw.get("name", "") else "real_robot")
    ops = {k: Operation(status="partial" if v.get("status") == "abstract" else v.get("status", "unknown"),
                        mode="abstract" if v.get("status") == "abstract" else "physical",
                        primitives=v.get("primitives", []), note=v.get("note"),
                        preconditions=v.get("preconditions", []), evidence=v.get("evidence"))
           for k, v in (raw.get("verbs") or {}).items()}
    return CapabilityProfile(name=raw["name"], version=str(raw.get("version", "?")), environment=env,
                             agent=raw.get("agent"), interface=raw.get("interface"),
                             evidence=list(raw.get("evidence") or [f"skills/{p.name}"]), operations=ops,
                             default_status=raw.get("default_status", "unknown"))


def available_profiles() -> list[str]:
    return sorted(p.stem for p in SKILLS_DIR.glob("*.yaml"))


def profile_from_agent_config(agent_yaml: str | Path, name: str | None = None,
                              op_map_path: str | Path = RULES / "operation_map.yaml") -> CapabilityProfile:
    """Read-only export: an agent.yaml's registered skills -> a capability profile via the reviewed mapping.
    Every verbs.yaml operation appears: those no mapped skill covers are `unsupported`, with the reason."""
    cfg = yaml.safe_load(Path(agent_yaml).read_text())
    op_map = yaml.safe_load(Path(op_map_path).read_text())
    verbs = yaml.safe_load((HERE.parent / "recipe_ir" / "verbs.yaml").read_text())["verbs"]
    skills = list((cfg.get("skills") or {}).keys())
    ops: dict[str, Operation] = {v: Operation(status="unsupported", note="no registered skill maps to it")
                                 for v in list(verbs) + ["other"]}
    need_all = set(op_map.get("transfer_requires_all", []))
    for sk in skills:
        entry = op_map["skills"].get(sk)
        if entry is None:
            continue
        for verb, status in (entry.get("operations") or {}).items():
            if verb == "transfer" and not need_all <= set(skills):
                continue
            cur = ops.get(verb)
            rank = {"unsupported": 0, "unknown": 1, "partial": 2, "supported": 3}
            if cur is None or rank[status] > rank[cur.status]:
                ops[verb] = Operation(status=status, primitives=[sk], note=entry.get("note"),
                                      evidence=f"{agent_yaml} skills.{sk} via operation_map.yaml")
            elif rank[status] == rank[cur.status]:
                cur.primitives.append(sk)
    env = "real_robot" if "real" in (cfg.get("name") or "") else "simulation"
    return CapabilityProfile(name=name or cfg.get("name", "agent"), version=f"export:{op_map.get('version')}",
                             environment=env, agent=cfg.get("name"), interface=",".join(cfg.get("interfaces") or []),
                             evidence=[str(agent_yaml), str(op_map_path), f"registered skills: {', '.join(skills)}"],
                             operations=ops, default_status="unsupported")


def profile_to_yaml(p: CapabilityProfile) -> str:
    out = {"name": p.name, "version": p.version, "environment": p.environment, "agent": p.agent,
           "interface": p.interface, "evidence": p.evidence, "default_status": p.default_status,
           "verbs": {k: {kk: vv for kk, vv in o.model_dump().items() if vv not in (None, [], "")}
                     for k, o in p.operations.items()}}
    return yaml.safe_dump(out, sort_keys=False, width=120)


# ------------------------------------------------------------------ interpretability (human profiles)
# A person can perform an instruction outside the operation vocabulary only if it is a readable instruction with a
# recognisable action. Garbled, truncated, hostile or "see elsewhere" text is NOT turned into a supported action.
ACTION_WORDS = set(CUES) | {
    "add", "stir", "pour", "place", "put", "serve", "sprinkle", "toss", "shake", "squeeze", "top", "spread", "fold",
    "roll", "wrap", "fill", "press", "flip", "turn", "remove", "set", "let", "rest", "chill", "refrigerate", "freeze",
    "boil", "simmer", "fry", "saute", "sauté", "roast", "grill", "toast", "whisk", "mash", "peel", "slice", "dice",
    "chop", "mince", "grate", "soak", "rinse", "wash", "dry", "pat", "strain", "line", "grease", "transfer", "divide",
    "arrange", "brush", "coat", "marinate", "taste", "adjust", "warm", "reheat", "steam", "scoop", "ladle", "puree",
    "purée", "combine", "bring", "reduce", "store", "keep", "dissolve", "soften", "scramble", "poach", "sear",
    "brown", "caramelize", "thicken", "skim", "discard", "reserve", "return", "scrape", "sift", "dust", "cream",
    "spoon", "drizzle", "dip", "dredge", "stuff", "tie", "trim", "core", "seed", "halve", "quarter", "shred", "crush",
    "smash", "pound", "pinch", "pierce", "prick", "score", "stretch", "flatten", "form", "pack", "layer", "assemble",
    "cook", "heat", "lower", "raise", "increase", "decrease", "continue", "repeat", "wipe", "open", "close", "insert",
    "submerge", "drop", "lift", "hold", "move", "slide", "invert", "unmold", "cut", "check", "test", "enjoy", "melt",
    "mix", "beat", "blend", "knead", "shape", "bake", "preheat", "cover", "uncover", "drain", "garnish", "season",
    "measure", "crack", "cool", "wait", "use", "make", "prepare", "squish", "massage", "rub", "infuse", "steep"}
ELSEWHERE = re.compile(r"\b(see (?:the )?(?:video|notes?|post|blog|link|photos?|above|below)|watch (?:the|my) video|"
                       r"as shown|click|link (?:above|below)|in the (?:video|post))\b", re.I)


def interpretable(text: str) -> tuple[bool, str]:
    """-> (ok, reason). Deliberately conservative: unknown is the honest answer for text a person could not act on."""
    from .extract import HOSTILE
    t = (text or "").strip()
    words = re.findall(r"[A-Za-zÀ-ÿ']+", t)
    if len(words) < 2:
        return False, "too short to be an instruction"
    letters = sum(c.isalpha() for c in t)
    if letters / max(len(t.replace(" ", "")), 1) < 0.6:
        return False, "not readable text"
    if HOSTILE.search(t):
        return False, "contains embedded instructions aimed at software"
    if ELSEWHERE.search(t):
        return False, "refers to content outside the recipe text"
    low = [w.lower() for w in words]
    if not any(w in ACTION_WORDS or (w.endswith("s") and w[:-1] in ACTION_WORDS) for w in low):
        return False, "no recognisable cooking action"
    return True, "readable instruction with a recognisable action"
