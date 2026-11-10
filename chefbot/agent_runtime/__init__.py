"""The FR3's agent runtime: agents (not just single skills) on ChefBot's robot layer, on every FR3 host the same way
(the MuJoCo trainsim, the real robot, a realsim behind the onboard server). Starter code: a researcher copies this
folder, owns the copy and may change anything in it; it runs from the copy (relative imports only; what it needs of
ChefBot is the robot connection: chefbot.host's robot layer under the hosts, chefbot.interface's chefbot-v1 skill API,
chefbot.runtime's model meters). README.md says how it works; the entry point is

    python -m <this package> run --agent DIR --host {sim:WORLD_DIR | real[:URL]} [--task NAME] [--args JSON]

    episode.py    run_agent(): programs as sandboxed processes, who holds the robot, events, budgets, the robot's link
    world.py      World: the host kept going at 15 Hz (a simulator stepped against the clock; a real host followed)
    actions.py    tick-v1's action handles on the FR3, composed into chefbot-v1 rows
    programs.py   skills and agents, their manifests, who may call whom
    hosts.py      the hosts from a spec; the link (offline, back)
    runlog.py     the robot-side run log (a starter tool)
    interface/    what programs import: agent_api.py (agent-v1), tick_v1.py (tick-v1); chefbot-v1 is ChefBot's
                  chefbot/interface/skill_api.py unless interface/skill_api.py is here
"""

from .episode import LIMITS, AgentEpisode, run_agent  # noqa: F401
