# ChefBot demo: front and back view

The demo UI is served by `chefbot/scripts/run_live.py`:

- `/` is the front view, for the user: the recipe book (Favorites, Last cooked, Downloaded), the ingredients in the
  kitchen as the robot last saw them, the cooking screen and the result with the video.
- `/back` is the back view: the full trajectory of a run (recipe search, job conversion, planner, every robot action),
  with the robot camera, the true map and the robot's belief map.

A recipe started on either page shows up live on the other.

## See the demo with a recorded run (no API key, no cost)

Run folders (videos, trajectories, maps) are not in git. Ask Simone for `frittata_demo_run.zip`.

1. Get the branch:

   ```
   git clone --branch demo-ux git@github.com:otaylor2023/ChefBot.git chefbot-demo
   cd chefbot-demo
   ```

   (or, in an existing clone: `git fetch origin && git checkout demo-ux`)

2. Add the recorded run:

   ```
   mkdir -p runs
   unzip /path/to/frittata_demo_run.zip -d runs
   ls runs
   ```

   `ls runs` must print `2026-12-06_180031_web_frittata_robocasa_s0`. The folder has to be directly inside `runs/`,
   not inside another folder created by the unzip.

3. Start the viewer from the repo root:

   ```
   PYTHONPATH=$PWD python -m chefbot.scripts.run_live --port 8791 --runs runs
   ```

   It prints `run viewer: http://127.0.0.1:8791`. A note that there is no `.env` is expected: viewing works without it.
   Viewing needs only Python with PyYAML (`pip install pyyaml`), plus ffmpeg for the thumbnails.

4. Open in the browser:

   - http://127.0.0.1:8791/ : the front view. The Frittata appears as "Last served" and as "cooked Dec 06" in
     Favorites. Click a recipe icon to see its ingredients and steps.
   - Click "Trajectory" on the "Last served" card: the back view on that run.
   - http://127.0.0.1:8791/?replay=2026-12-06_180031_web_frittata_robocasa_s0 : the run played through the cooking
     screen, then the result with the video (about a minute; add `&jump=end` to go straight to the result).

   Nothing is uploaded: the page reads the run folder from disk.

5. Stop with Ctrl+C.

## Cooking for real (paid)

"Find recipe" and "Cook this" on the front, and "Run" on the back, make real LLM calls. They need:

- RoboCasa installed (the robocasa conda environment), and the viewer started with that environment's Python;
- `ANTHROPIC_API_KEY` in a `.env` file at the repo root.

Costs: finding a recipe is about $0.05 to $0.20; a full cook is about $0.50 to $1.50 (capped at $3 from the front).
A recipe found online is filed under Downloaded with its icon, whichever page started it, and can be cooked again from
the front.
