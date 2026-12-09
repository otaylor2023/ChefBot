"""The campaign CLI must load API keys like every other subcommand (12-08: an agent pilot ran with no key)."""
import recipe_agent.__main__ as M
import recipe_agent.campaign as C
import recipe_agent.envfile as E


def test_campaign_cli_loads_env_before_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(E, "load_env", lambda *a, **k: calls.append("env"))
    monkeypatch.setattr(C, "main", lambda argv: calls.append(("campaign", argv)))
    M.main(["campaign", "validate"])
    assert calls == ["env", ("campaign", ["validate"])]
