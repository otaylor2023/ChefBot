"""The data contracts (plan: "Minimal data contracts"). Unknown and failed are distinct everywhere:
a verdict is "pass" | "fail" | "unknown", and a missing fact stays None, never a default.
"""
from __future__ import annotations
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field

Verdict = Literal["pass", "fail", "unknown"]
Force = Literal["hard", "soft"]
Dimension = Literal["request", "dietary", "inventory", "equipment", "capability", "preference", "extraction"]
Label = Literal["eligible", "missing_ingredients", "needs_assistance", "needs_clarification", "excluded"]

LABEL_TEXT = {
    "eligible": "Eligible under the supplied snapshot (passes modeled constraints)",
    "missing_ingredients": "Missing ingredients only",
    "needs_assistance": "Needs assistance or another capability",
    "needs_clarification": "Needs clarification (unknown facts)",
    "excluded": "Excluded (fails a hard constraint)",
}


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------------ request
class Constraint(_M):
    id: str                                  # c1, c2 ... stable within a request
    kind: Literal["diet", "exclude_ingredient", "require_ingredient", "max_time", "dish", "cuisine",
                  "protein", "avoid_equipment"]
    value: str                               # gluten_free, chicken, oven, 30 (minutes) ...
    force: Force
    scope: list[str] = Field(default_factory=lambda: ["shared"])   # guest ids it comes from
    source_text: str                         # the request words it came from (evidence)
    origin: Literal["parsed", "clarification", "structured", "llm"] = "parsed"
    note: str | None = None
    # max_time only: "under 15 min" is strict (< 15); "15 min or less", "at most 15", "in 15 min" are inclusive
    # (<= 15). None means inclusive (older requests).
    comparison: Literal["under", "at_most"] | None = None


class Guest(_M):
    id: str                                  # "me", "g1", ...
    label: str                               # the request's words ("my guest")
    restrictions: list[str] = Field(default_factory=list)   # constraint ids


class Clarification(_M):
    id: str
    question: str
    blocking: bool
    about: list[str] = Field(default_factory=list)   # constraint ids


class Unsupported(_M):
    """A requirement the parser CAPTURED but no rule can VERIFY (halal, low-FODMAP, 'not too spicy'). Recognizing it
    is not support: a hard one blocks with a question, a soft one is stated as unchecked. Never mapped silently onto a
    rule that only approximates it."""
    id: str                                  # u1, u2 ...
    text: str                                # the requirement as understood ("halal", "pescatarian", "not too spicy")
    force: Force
    scope: list[str] = Field(default_factory=lambda: ["shared"])
    source_text: str
    why: str                                 # why it cannot be checked
    origin: Literal["parsed", "llm"] = "parsed"
    constraint_id: str | None = None         # a placeholder constraint that stands for it, if one exists


class RecentMeal(_M):
    """Something the person already ate. Context only: it never becomes a constraint by itself."""
    text: str                                # "Indian", "pasta", "chicken curry"
    cuisine: str | None = None
    dish: str | None = None
    protein: str | None = None
    when: str | None = None                  # "earlier", "last night", "twice this week"
    source_text: str


class Variety(_M):
    """An explicit wish for something different (or the same again). Soft = ranking and search steering only;
    hard only when the person says so ("anything but Indian"). Never inferred from a recent meal alone, except the
    word 'already' ('I already had pasta'), which is recorded as a soft assumption."""
    mode: Literal["different", "same"] = "different"
    avoid: list[str] = Field(default_factory=list)       # cuisines / dishes / proteins to steer away from
    force: Force = "soft"
    source_text: str
    inferred: bool = False                    # True when read from 'already had X' rather than stated outright


class MealRequest(_M):
    id: str
    text: str
    meal: str | None = None                  # dinner, lunch ...
    servings: int | None = None              # None = not stated: quantities are checked against the recipe's yield
    servings_source: str | None = None
    guests: list[Guest] = Field(default_factory=list)
    constraints: list[Constraint] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    clarifications: list[Clarification] = Field(default_factory=list)
    unsupported: list[Unsupported] = Field(default_factory=list)
    history: list[str] = Field(default_factory=list)   # follow-up turns applied on top of `text`
    recent_meals: list[RecentMeal] = Field(default_factory=list)
    variety: Variety | None = None

    def hard(self) -> list[Constraint]:
        return [c for c in self.constraints if c.force == "hard"]

    def soft(self) -> list[Constraint]:
        return [c for c in self.constraints if c.force == "soft"]


# ------------------------------------------------------------------ kitchen
class Quantity(_M):
    amount: float | None                     # None = not stated
    unit: str | None                         # canonical: g, ml, count, or a named count unit (can, clove, ...)
    raw: str | None = None


class UnitFact(_M):
    """An explicit, supplied unit fact for ONE kitchen item ("1 clove = 5 g", "1 lemon = 45 ml juice"), e.g. weighed or
    from the label. The checker converts only through facts like these (or the reviewed density table); it never
    guesses a size or density."""
    amount: float = 1.0
    unit: str                                # "clove", "count", "tbsp" ...
    equals: float
    equals_unit: str                         # "g", "ml" ...
    source: str = "supplied snapshot"        # where the fact comes from (weighed, label, ...)


class InventoryItem(_M):
    id: str
    name: str
    quantity: Quantity | None = None         # None = present, amount unknown
    state: str | None = None                 # whole, chopped, raw, cooked ...
    available: bool = True
    accessible: bool | None = None           # None = not known; False blocks use
    location: str | None = None
    facts: dict[str, bool | None] = Field(default_factory=dict)   # product label facts: {"gluten_free": true}
    composition: list[str] | None = None     # label ingredient list, when known
    evidence: str = "supplied snapshot"
    # scenario testing only: "sufficient" = the amount is ASSUMED to cover any recipe (not measured). The inventory
    # check reports it as an assumption; it never changes presence, state, or dietary facts.
    quantity_assumption: Literal["sufficient"] | None = None
    unit_facts: list[UnitFact] = Field(default_factory=list)


class EquipmentItem(_M):
    id: str
    name: str
    available: bool = True
    note: str | None = None


class KitchenSnapshot(_M):
    id: str
    version: int
    captured_at: str
    capability_profile: str
    ingredients: list[InventoryItem]
    equipment: list[EquipmentItem]
    staples: list[str] = Field(default_factory=list)   # declared as present in sufficient amounts
    inventory_complete: bool = True          # True: an unlisted ingredient is absent; False: unlisted = unknown
    equipment_complete: bool = True          # same for equipment
    notes: list[str] = Field(default_factory=list)
    # set only on a SIMULATED snapshot made by scenario testing: {kind, seed, base, assumptions[], expect{}, target}
    scenario: dict | None = None

    def ref(self) -> str:
        return f"{self.id}@v{self.version}"

    def fingerprint(self) -> str:
        """Content hash (ignores captured_at): an edit that keeps id@version still changes this."""
        import hashlib
        return hashlib.sha256(self.model_dump_json(exclude={"captured_at"}).encode()).hexdigest()[:12]


# ------------------------------------------------------------------ capabilities
class Operation(_M):
    status: Literal["supported", "partial", "unsupported", "unknown"]
    primitives: list[str] = Field(default_factory=list)
    # "abstract": the change is represented as state only (chefbot_robocasa_abstract: cut, add_ingredient); loaded as
    # status partial, so it never counts as fully supported, and labelled abstract wherever it is shown
    mode: Literal["physical", "abstract"] = "physical"
    note: str | None = None
    preconditions: list[str] = Field(default_factory=list)
    evidence: str | None = None


class CapabilityProfile(_M):
    name: str
    version: str
    environment: Literal["human", "simulation", "real_robot"]
    agent: str | None = None
    interface: str | None = None
    evidence: list[str] = Field(default_factory=list)
    operations: dict[str, Operation]         # recipe verb (or verb/style) -> support
    default_status: Literal["supported", "unsupported", "unknown"] = "unknown"   # "supported" only in an assumed profile
    # set only on a profile derived by scenario testing (e.g. all skills ASSUMED); never a statement about hardware
    scenario: dict | None = None

    def fingerprint(self) -> str:
        import hashlib
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]

    def lookup(self, verb: str, style: str | None = None) -> tuple[str, Operation]:
        key = f"{verb}/{(style or '').lower()}"
        if style and key in self.operations:
            return key, self.operations[key]
        if verb in self.operations:
            return verb, self.operations[verb]
        return verb, Operation(status=self.default_status, note="not in the profile")


# ------------------------------------------------------------------ recipes
class EvidenceRef(_M):
    kind: Literal["ingredient_line", "instruction", "title", "page", "kitchen", "rule", "request", "profile", "hint"]
    text: str
    where: str | None = None                 # url, snapshot ref, rule id ...


class IngredientReq(_M):
    id: str                                  # i1, i2 ...
    raw: str                                 # the source line, verbatim
    name: str                                # normalized name
    quantity: Quantity
    optional: bool
    prep: list[str] = Field(default_factory=list)       # chopped, beaten ... (preparation the recipe implies)
    cooked_form: str | None = None           # "cooked" when the recipe needs it already cooked


class EquipmentReq(_M):
    name: str                                # canonical equipment name
    how: Literal["mentioned", "implied"]
    evidence: str


class SourceStep(_M):
    id: str                                  # s1 ...
    text: str                                # the source sentence
    operations: list[str]                    # recipe verbs found in it ("cue" pre-screen) or from the IR
    styles: dict[str, str] = Field(default_factory=dict)
    origin: Literal["cue", "ir", "ingredient_list"] = "cue"
    optional: bool = False
    implied_by_ingredient: str | None = None   # prep implied by an ingredient line ("1 onion, diced")


class RecipeCandidate(_M):
    id: str                                  # r_<sha8 of url>
    url: str
    title: str
    fetched_at: str
    content_hash: str                        # sha256 of the fetched page
    source_kind: str                         # json-ld | html-text-fallback | text
    servings: float | None
    servings_raw: str | None = None
    total_time_min: float | None = None
    cuisine: str | None = None               # recipeCuisine when the page states it
    image: str | None = None                 # schema.org image URL from the page (display only; never checked)
    description: str | None = None           # the page's own one-line description (display only)
    ingredients: list[IngredientReq]
    equipment: list[EquipmentReq]
    steps: list[SourceStep]
    edges: list[tuple[str, str]] = Field(default_factory=list)   # step ordering from the IR (if extracted)
    extraction_errors: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)              # e.g. embedded instructions found on the page
    ir_status: str | None = None             # recipe_ir interpret status when the LLM extractor ran
    ir: dict[str, Any] | None = None         # the Recipe IR (model_dump) when extracted
    found_by: list[str] = Field(default_factory=list)           # query ids that surfaced it
    found_via: list[str] = Field(default_factory=list)          # roundup page(s) whose link led here (source trail)
    source_text: str = ""


# ------------------------------------------------------------------ results
class ConstraintResult(_M):
    candidate_id: str
    constraint_id: str                       # request constraint id, or kitchen:<...>, profile:<...>
    dimension: Dimension
    verdict: Verdict
    subject: str | None = None               # the ingredient / equipment / step it is about
    evidence: list[EvidenceRef] = Field(default_factory=list)
    missing: str | None = None               # missing amount, unsupported step ...
    explanation: str


class Blocker(_M):
    dimension: Dimension
    verdict: Literal["fail", "unknown"]
    constraint_id: str
    subject: str | None
    explanation: str
    change_needed: str                       # what would have to change for this to pass


class Recommendation(_M):
    candidate_id: str
    variant_id: str                          # == candidate_id, or candidate_id#omit:<ingredient> ...
    variant_changes: list[str] = Field(default_factory=list)
    title: str
    url: str
    label: Label
    dimensions: dict[str, Verdict]
    blockers: list[Blocker]
    preference: dict[str, Any]               # score, matched, missed
    results: list[ConstraintResult]
    snapshot: str
    profile: str
    rank: int | None = None
    # why it is (not) usable, one of: feasible | confirmed_infeasible | unresolved | extraction_failure
    # (retrieval failures have no candidate; they are counted per run in RunResult.outcomes)
    outcome: Literal["feasible", "confirmed_infeasible", "unresolved", "extraction_failure"] = "unresolved"
    outcome_reason: str = ""


OUTCOME_TEXT = {"feasible": "Feasible under the modeled constraints",
                "confirmed_infeasible": "Confirmed infeasible (a known fact fails)",
                "unresolved": "Unresolved (a needed fact is unknown)",
                "extraction_failure": "Extraction failure (the page's recipe could not be read)",
                "retrieval_failure": "Retrieval failure (no page to read)"}


class HandoffStep(_M):
    id: str
    text: str                                # source wording
    operations: list[str]
    depends_on: list[str]
    capability: Verdict
    capability_notes: list[str] = Field(default_factory=list)


class PlanningHandoff(_M):
    run_id: str
    candidate_id: str
    variant_id: str
    variant_changes: list[str]
    recipe: dict[str, Any]                   # title, url, content_hash, fetched_at, servings
    snapshot: str                            # id@version actually checked
    profile: str
    eligibility: Literal["eligible", "blocked"]
    label: Label
    requirements: dict[str, Any]             # ingredients (scaled, matched), equipment
    steps: list[HandoffStep]
    dependency_source: str
    constraint_results: list[ConstraintResult]
    assumptions: list[str]
    remaining_blockers: list[Blocker]
    validation: dict[str, Any]               # schema_ok, cycles, unsupported_steps, stale ...
    job: dict[str, Any] | None = None        # recipe_ir.to_job output (IR only); never filtered of unsupported steps
    scenario: dict[str, Any] | None = None   # active test-scenario assumptions (simulated snapshot / assumed profile)
    note: str = "Planning artifact only: no executable robot calls. A plan under assumptions, not an execution guarantee."


class TraceEvent(_M):
    run_id: str
    event_id: str
    parent_id: str | None = None
    stage: str
    ts: str
    summary: str
    candidate_id: str | None = None
    constraint_ids: list[str] = Field(default_factory=list)
    input: Any = None
    output: Any = None
    evidence: list[EvidenceRef] = Field(default_factory=list)
    error: str | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None
    # graph metadata: kind (user | llm | code | external | cache), fn (module.function that ran), cause (event id
    # that triggered it), children (events recorded while it ran), cards/candidates it produced
    meta: dict | None = None
