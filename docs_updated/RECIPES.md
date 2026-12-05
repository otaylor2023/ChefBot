# Recipes to robot jobs

How a recipe becomes something the robot cooks: a recipe's text, a URL, or just a dish's name searched on the web
turns into a checked Recipe IR, then into a ChefBot job, then into a plan the agent runs in the symbolic kitchen or
in RoboCasa. This page describes the code as it is on `full-recipe` plus the uncommitted work in the working tree
(28 Nov 2026).

## Who built what

| Part | Who | Where |
|---|---|---|
| Recipe IR: schema, verbs, extractor, state engine, checks, guarded repair, action-ready instructions, skills profiles, recipe chooser, compile to a job, RecipeBench | Jack (Jtop13 / Jake in git) | `recipe_planning/` (merged into `full-recipe` in b3493f4) |
| The agent loop, judge, symbolic kitchen, RoboCasa cooking state | Olivia (otaylor2023) | `chefbot/agent/`, `chefbot/environments/symbolic/world.py`, `chefbot/environments/robocasa/kitchen_state.py` |
| The planner (`--plan-from prompt`), memory, run pages | Simone (Simone Surdi) | `chefbot/agent/plan/planner.py`, `chefbot/agents/kitchen_planner/prompts/planner.md` |
| Uncommitted, Simone's: web search for a dish (`find_recipe`), kitchen mapping (`web_job`), one-command pipeline (`cook`), grounded `done_when` and deadlines, libraries, replay, trace and Harbor pages | Simone | `recipe_planning/find_recipe.py`, `recipe_planning/recipe_ir/find.py`, `recipe_planning/recipe_ir/library.py`, `chefbot/scripts/`, `chefbot/agent/plan/conditions.py`, `chefbot/library.py`, `chefbot/libraries/` |

## The pipeline at a glance

```text
dish name ──search LLM + page fetch──> recipe.txt (the page's own schema.org Recipe, translated to English)
URL / text ─────────────────────────────────┘
        │
        ▼  recipe_planning (Jack)
extract (LLM) ──> Recipe IR ──> checks + state engine ──> one guarded repair (LLM) ──> result.json
        │
        ▼  no LLM
actions.json: action-ready instructions + feasibility against a skills profile ──> job.yaml (Jack's steps)
        │
        ▼  chefbot/scripts/web_job.py (Simone)
map ingredients and tools onto the kitchen's kinds (LLM, checked by code) ──> chefbot/jobs/web_<dish>.yaml
        │
        ▼  chefbot/scripts/run_agent.py --plan-from prompt
planner (LLM) writes a plan with grounded done_when ──> executor + judge run it ──> ground-truth success check
```

One command runs all of it:

```sh
python -m chefbot.scripts.cook "uova in purgatorio"
python -m chefbot.scripts.cook "salsiccia e funghi" --seed 1 --max-cost 3
python -m chefbot.scripts.cook "uova in purgatorio" --env robocasa --video --open
python -m chefbot.scripts.cook "uovo sbattuto" --code-map --open      # also records which repo code each step ran
```

`chefbot/scripts/cook.py` runs the three stages below as subprocesses, each one a script you can also run by hand,
stops at the first stage that fails, and writes `runs/cook/<date>_<dish>/`: each stage's output, `summary.json`,
and `trace.html` (built by `chefbot/scripts/trace_view.py`: every LLM call with what it was sent and answered, the
code checks between them, the plan, each executor turn, the outcome and the video). Other flags: `--pick N` (use
the Nth ranked page), `--library`. Keys come from `.env` (`OPENROUTER_API_KEY`). Every stage calls a paid LLM.

## Stage 1: find the recipe and extract it (recipe_planning)

### Getting the recipe text

- **A dish's name** (Simone, uncommitted): `recipe_planning/find_recipe.py` asks an LLM with web search
  (OpenRouter's web plugin, `anthropic/claude-sonnet-5.5` by default, `RECIPE_SEARCH_MODEL` to change it) for
  candidate pages. Each page is then fetched and kept only if it carries schema.org Recipe data, so **the recipe text
  always comes from the page, never from the LLM**. Pages are ranked by how well their recipe name matches the dish
  (accents and case ignored), then by the search's order. The chosen recipe is translated to English by a second LLM
  call, which records whether every ingredient and step survived (`recipe_planning/recipe_ir/find.py`).
- **A URL or a file** (Jack): `recipe_planning/recipe_ir/adapters.py` turns a `.txt`, an `.html` or a URL into a
  `SourceDocument` (sections for ingredients and instructions). `recipe_planning/fetch_recipes.py` saves pages in
  bulk; `recipe_planning/URL_SETUP.md` explains the URL list.

```sh
cd recipe_planning
python find_recipe.py "uova in purgatorio"                  # search + fetch: the candidates and the chosen recipe
python find_recipe.py "uova in purgatorio" --steps --job    # + extract into steps + compile Jack's job
python find_recipe.py "uova in purgatorio" --pick 2 --steps # the 2nd ranked page instead
```

A find run is a folder `recipe_planning/runs/find/<date>_<dish>/`: `search.json`, `candidates.json`,
`recipe.orig.txt`, `recipe.meta.json` (URL, title), `translate.json`, `recipe.txt` (what the extractor reads),
with `--steps` a `steps__<model>__<time>/` run folder, and with `--job` a `job.yaml`. Recipe text belongs to its
authors: `runs/` stays local.

### The Recipe IR

The schema is `recipe_planning/recipe_ir/schema.py`: ingredients (with `needs_cooking` for eggs, meat, fish),
containers, steps, choices and rules. A step has a `verb`, an optional `style` (dice, fry, scramble), inputs that are
either consumed food or required equipment state, an output, a container, params (`temp_c`, `heat`, `duration_s`,
or `unresolved` when the text leaves it open), an `until` cue (time, visual, temp, texture, unresolved), and
evidence: an exact quote from the source, or a reason when it is inferred.

The verbs are `recipe_planning/recipe_ir/verbs.yaml`, version 0.5: 24 verbs, each with a one-line description for
the extractor, what it `needs` and the states it `sets`.

| Verb | Sets | Needs |
|---|---|---|
| `crack` | `form: cracked` (one input) | |
| `cut` | `form: cut` (one input; style in `style`) | |
| `beat` | `form: beaten` (one input) | |
| `knead` | `form: kneaded` | |
| `shape` | `shaped: true` | |
| `blend` | `form: blended` | |
| `melt` | `form: melted` | a heat source |
| `cook`, `bake` | `cooked: true`, and every base ingredient in the output counts as cooked | a heat source |
| `cool` | `cooled: true` | |
| `preheat` (equipment) | `temp_c` from params | |
| `heat` (equipment) | `heat` from params (low / medium / high or unresolved) | |
| `prepare_container` (equipment) | `prepared: true` | |
| `cover` / `uncover` (equipment) | sets / unsets `covered` | |
| `turn_off` (equipment) | unsets `temp_c` and `heat` | |
| `transfer` | nothing | a destination container |
| `mix`, `measure`, `season`, `portion`, `wait`, `drain`, `garnish` | nothing | |

### Extraction, checks and repair

`recipe_planning/recipe_ir/llm_extractor.py` (prompt version 0.7) asks any model for the IR as JSON: `gpt-*`
(OpenAI), `openrouter:<vendor/model>` or `ollama:<name:tag>` (local). `find_recipe.py` uses
`openrouter:anthropic/claude-sonnet-5.5`; `run_recipe.py` defaults to `RECIPE_MODEL`.

Then `recipe_planning/recipe_ir/recipe_pipeline.py` validates it with no LLM:

- **Evidence** (`recipe_ir/checks.py`): every quote must be found in the source; stated steps need a quote and
  inferred ones a reason; a cooking step must be supported by its sentence; heat, temperature and duration params
  must be stated in the text; how much of the instruction text the steps cite (coverage).
- **State engine** (`recipe_ir/engine.py`): a symbolic dry run that applies each verb's `sets` to a predicted world.
  It flags unknown refs and verbs, too many inputs, a `cook` or `melt` with no heated container, a `transfer` with no
  destination, a required state no verb ever sets, unused ingredients or outputs, and a base ingredient that needs
  cooking but is still raw in a final item. It is not physics: `cooked` is a rule effect, not doneness.
- **Dependencies** between steps, from the refs and the rules.

Findings come in two kinds. Extraction errors (the representation is broken) get **one guarded repair**: the model
sees the findings and per-error hints, and the repair is kept only if it strictly reduces extraction errors, does not
worsen the evidence, and quotes every step it adds. Recipe findings (the representation is fine, the recipe itself has
a gap, such as an egg never cooked) are reported and never repaired, so the loop does not teach the model to invent
steps.

### Action-ready instructions and feasibility

`recipe_planning/recipe_ir/actions.py` (no LLM) turns the validated IR into `actions.json`:

- `instructions`: robot independent. Per step: what is acted on, equipment and the state it must be in, settings,
  where the result goes, how completion is recognised and what senses it (timer, thermometer, camera, touch, or ask
  a person), which steps come first, the stage it can run in, the tools it needs (`recipe_ir/tools.yaml`), the rules,
  and open questions.
- `feasibility`: what one **skills profile** can do with those instructions. A profile rates each verb, or
  `verb/style`, as `supported`, `partial` or `unsupported`, with the primitives and a note. Jack's
  `recipe_planning/skills/chefbot_sim.yaml` describes the simulated ChefBot agent; changing the profile never changes
  the instructions.

`recipe_planning/recipe_ir/to_job.py` (`compile_job`) turns `actions.json` into a ChefBot job: the main-path steps
in the recipe's own words, a `done_when` from each step's completion cue or effect, `depends_on`, and hints that carry
the durations, the recipe's cues, open questions and `ROBOT PARTIAL` / `ROBOT UNSUPPORTED` notes. Unsupported steps
are listed in `source.needs_a_person`. This job has no `symbolic:` block, so it does not run on its own.

Offline (no API call), from `recipe_planning/`:

```sh
python run_recipe.py --input recipes/onion_egg.txt --replay recipes/gold/onion_egg.gold.json   # a recorded extraction
python to_job.py runs/<run>/actions.json --out onion_egg_job.yaml                              # compile it to a job
python choose_recipe.py --corpus <folder of .txt recipes> --pantry "eggs, tomatoes, rice"      # pick a recipe from a pantry
```

The replay of the onion and egg recipe gives 6 steps (cut, heat, cook/saute, beat, transfer, an optional garnish),
the recipe finding "egg remains raw in egg_mix", two unresolved items (heat level, oil amount), and against
`chefbot_sim`: 2 supported, 2 partial (cook, beat), 1 unsupported (cut).

`recipe_planning/choose_recipe.py` (no LLM) ranks recipes in a corpus by what the pantry has, what is missing (to
ask about, never to buy), diet and exclusions, and robot fit against the skills profile. Jack's corpus is not in this
repo.

**RecipeBench** (`recipe_planning/bench/`, see `recipe_planning/bench/README.md`) measures the extractor across
models and under perturbations (shuffled ingredients, blog noise, headings removed), with and without repair. Results
and findings are in `recipe_planning/FINDINGS.md`; the goal in `recipe_planning/GOAL.md`.

## Stage 2: map the recipe onto the kitchen (web_job)

`chefbot/scripts/web_job.py` (Simone, uncommitted) reads a find run folder and writes `chefbot/jobs/web_<dish>.yaml`:

```sh
python -m chefbot.scripts.web_job recipe_planning/runs/find/<run>       # -> chefbot/jobs/web_<dish>.yaml
```

A web recipe names things the kitchen does not have (passata, garlic, Parmigiano) and quantities a one-arm robot
will not cook (4 eggs). **One LLM call** (`anthropic/claude-sonnet-5.5`) maps each ingredient and tool to a kind the
symbolic kitchen has (from the library's `kitchen_symbolic.yaml`), or to null, and says whether each food is served.
Code refuses any kind the kitchen does not have. The prompt tells the LLM to add gadgets the dish needs even when the
recipe does not list them: the egg cracker, a bowl and the whisk when eggs are beaten or scrambled. The call is saved as `kitchen_map.json` in the find run folder.

The job it writes has:

- `symbolic.objects`: one of each mapped food (cold ones in the fridge), the cookware, utensils, gadgets, a plate
  (or a bowl for a dish made without heat);
- `prompt`: the English recipe, Jack's extracted step goals (from his `job.yaml`; steps the skills profile rates
  unsupported are marked "needs a person: skip it"), what was swapped and what was left out. **No `steps:`**: the planner plans it;
- `success`: each served food on the plate and at its last cook stage before the spoiled ones (from the timing
  table); forbidden: any burner on, anything burnt or overcooked, the fridge open. A dish with no cookware is served
  in the bowl, nothing may be heated, and an egg must be `beaten` if the recipe brings a whisk;
- a `robocasa:` section only when every object has a RoboCasa 3D model (the library's `kitchen_robocasa.yaml`:
  egg, tomato, sausage, steak, mushroom, corn, pan, bowl, plate, wooden spoon). `cook --env robocasa` stops if the
  job has none.

Jack's IR is used here as text only: his step goals go into the prompt, but neither his states nor his `done_when`
reach the run. `chefbot/` never imports `recipe_ir`; the two meet through files.

## Stage 3: plan and cook (run_agent)

```sh
python -m chefbot.scripts.run_agent --task chefbot/jobs/web_uova_in_purgatorio.yaml --plan-from prompt --narrate --operator continue
```

The planner (`chefbot/agents/kitchen_planner/prompts/planner.md`) reads the job's prompt, what the robot knows of the
kitchen and its skills, and submits a plan. Code checks the plan before the run (`check_plan` in
`chefbot/agent/plan/planner.py`). Every `done_when` must be **grounded** (`chefbot/agent/plan/conditions.py`):
written in the observer's own lines, such as `tomato: inside pan; tomato: cook state = cooked`, `egg: heat >= 2:00`,
`every burner: off`, so that code, not an LLM, decides it during the run and every object and stage it names exists
in this kitchen. A step can also carry a `deadline` (for example `tomato: heat >= 2:30`), watched during the run; the
executor is warned 45 s of heat before it passes. A condition that does not parse is left to the LLM judge, as
before. Then the executor and judge run the plan as described in [README.md](README.md) and HARNESS.md, and the
job's success check decides the outcome.

### Replay, trace and viewers

```sh
python -m chefbot.scripts.replay runs/<run> --video                      # the same run again with no LLM (recorded replies)
python -m chefbot.scripts.trace_view runs/cook/<date>_<dish> --open      # rebuild a cook run's trace page
python -m chefbot.scripts.run_view runs/<run> --open                     # turn by turn with the kitchen's state
python -m chefbot.scripts.to_harbor runs/<run>                           # the run as a Harbor job in runs/harbor/
python -m chefbot.scripts.harbor_page runs/harbor/<job>/<trial> --open   # a static page for one Harbor trial
python chefbot/scripts/codemap.py OUT.json -- -m chefbot.scripts.web_job <args>   # which repo code a stage ran
```

`replay` feeds the run's recorded planner and executor replies back in order, with the same seed and the library the
run recorded, and says where the new run departs from the old one. It is how a video or a code map is added to a run
after the fact, for free. The Harbor export (`to_harbor`) writes Harbor's layout (ATIF trajectory, the video, the
success check as the verifier's reward) so the course's `harbor view` can browse ChefBot runs.

## Libraries: which verbs, skills and kitchens

A library (`chefbot/library.py`, `chefbot/libraries/<name>/library.yaml`) is one coherent choice of:

- `recipe.verbs`: the Recipe IR verbs and the states each sets (the extractor's prompt, the schema and the state
  engine read it);
- `skills.<kitchen>`: per verb, what the robot can do in that kitchen; `skills.recipe` is the profile the
  feasibility report uses;
- `kitchens.<name>`: the symbolic and RoboCasa kitchens' kinds, what holds what, spoiled stages, which recipe states
  the kitchen `represents`, RoboCasa's 3D models, and the settings `web_job` uses;
- `timing`: cook stages per food and robot durations.

| Library | What it is |
|---|---|
| `jack` (default) | What ran before libraries existed. It points at Jack's own `recipe_planning/recipe_ir/verbs.yaml` and `recipe_planning/skills/chefbot_sim.yaml` (one profile for both kitchens), so it follows his files, and its kitchens and timing are what was hard-coded. Not strict |
| `chefbot` | Ours to change: its own `verbs.yaml` (a copy, identical today), skills rated per kitchen against the code (`skills_symbolic.yaml`, `skills_robocasa.yaml`), and `strict: true`: a verb rated supported or partial must leave a state the kitchen represents, or the library refuses to load |

Select one with `--library jack|chefbot` (on `cook`, `web_job`, `run_agent`, `replay`) or `CHEFBOT_LIBRARY=<name>`
for any script. The choice is read once per process, before any kitchen module loads, and passed on to
subprocesses; `recipe_planning/recipe_ir/library.py` reads `CHEFBOT_LIBRARY` without importing `chefbot`, and with
it unset `recipe_planning` uses its own files exactly as before.

```sh
python -m chefbot.library list
python -m chefbot.library check jack      # 6 errors (reported, since jack is not strict), 4 gaps
python -m chefbot.library check chefbot   # 0 errors, 4 gaps
```

Where the two differ (the skills ratings): `chefbot` rates `cool` and `melt` unsupported in both kitchens (the
kitchens have no cooled or melted state); `crack` and `beat` supported in the symbolic kitchen (the egg cracker, the
whisk or a spoon) and unsupported in RoboCasa; `cook/scramble` unsupported in RoboCasa.

## Results so far

Cook runs in `runs/cook/` (20 to 27 Nov 2026, one seed each), all passing their job's success check: frittata,
patate in padella, pomodori in padella, salsiccia e funghi, uova strapazzate, uovo sbattuto (3 runs), uova al
tegamino (typed as "prepare for me uova al tegamino") in the symbolic kitchen, and uova in purgatorio in RoboCasa
(plus its replay). The cooking stage took 36 to 118 turns and $0.23 to $0.90 per run. These show the pipeline end to
end; they are not an evaluation (no repeated seeds, and the success checks are the weak ones described below).

## Known limits

- **The success check is weak.** It tests where each served food ends up and its cook stage, plus burners off,
  nothing burnt and the fridge closed. It does not test the recipe's other states (cracked, beaten except for a raw
  dish with a whisk, cut, mixed, seasoned), the order of steps, or whether Jack's steps were followed.
- **Many verbs set no state.** `mix`, `transfer`, `measure`, `season`, `portion`, `wait`, `drain` and `garnish` set
  nothing in `verbs.yaml`, so neither the state engine nor a kitchen can tell whether they happened.
- **Most recipe states have no kitchen to show them.** The symbolic kitchen shows `cooked`, `form=cracked`,
  `form=beaten` and `heat` (on or off only, no low / medium / high). RoboCasa shows only `cooked` and `heat`. Neither
  shows cooled, covered, blended, cut, kneaded, melted, prepared, shaped or `temp_c` (`python -m chefbot.library
  check`).
- **Crack and beat are symbolic only.** They need the egg cracker and whisk gadgets of the symbolic kitchen;
  RoboCasa has no cracked or beaten state and no such gadgets, so a dish that cracks or beats eggs runs only with
  `--env symbolic`.
- **The `jack` library is not coherent.** Jack's single profile rates `cool` supported and `crack`, `beat`, `melt`
  partial in RoboCasa, where the kitchen cannot show the result. `check jack` reports these; it still loads, to keep
  his version as it ran.
- **RoboCasa only for a few objects.** A web job gets a RoboCasa section only if every object has one of the 3D
  models listed above; anything else runs in the symbolic kitchen only.
- **Ingredients are simplified.** One of each food, one portion; liquids (water, milk, stock, wine), oils,
  seasonings and herbs the kitchen lacks are left out, and the robot skips their steps. Cooking time comes from
  seconds of heat in the timing table, not from what the food looks like.
- **Everything is in simulation.** None of this has run on the real robot. Every stage calls a paid LLM except
  replay, the viewers, the library check, and the offline `run_recipe --replay`, `to_job` and `choose_recipe`.
- **Search depends on the web.** It needs pages with schema.org Recipe data and a search LLM that cites real URLs;
  the translation can change the number of ingredients or steps (the run warns when it does).
