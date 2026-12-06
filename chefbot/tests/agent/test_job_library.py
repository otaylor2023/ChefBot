"""A job can name the library it needs (`library: chefbot`); run_agent restarts itself with it (scripts/run_agent.py)."""

import pytest

from chefbot import library
from chefbot.scripts import run_agent
from chefbot.tests.agent.test_memory import REPO

JOB = str(REPO / "chefbot/jobs/covered_egg.yaml")


@pytest.fixture
def execv(monkeypatch):
    calls = []
    monkeypatch.setattr(run_agent.os, "execv", lambda exe, args: calls.append(args))
    return calls


def test_a_job_that_needs_the_chefbot_library_restarts_the_run_with_it(monkeypatch, execv):
    monkeypatch.setattr(library, "selected", lambda: "jack")
    monkeypatch.delenv(library.ENV, raising=False)
    run_agent._use_the_jobs_library(["--task", JOB, "--env", "robocasa"])
    assert execv and execv[0][-4:] == ["--task", JOB, "--env", "robocasa"]
    assert run_agent.os.environ[library.ENV] == "chefbot"


def test_already_on_it_nothing_happens(monkeypatch, execv):
    monkeypatch.setattr(library, "selected", lambda: "chefbot")
    run_agent._use_the_jobs_library(["--task", JOB])
    assert execv == []


def test_an_explicit_other_library_is_refused(monkeypatch, execv):
    monkeypatch.setattr(library, "selected", lambda: "jack")
    with pytest.raises(SystemExit, match="needs the chefbot library"):
        run_agent._use_the_jobs_library(["--task", JOB, "--library", "jack"])
    assert execv == []


def test_a_job_without_the_key_runs_on_whatever_is_selected(execv):
    run_agent._use_the_jobs_library(["--task", str(REPO / "chefbot/jobs/lessons_rc_egg.yaml")])
    run_agent._use_the_jobs_library(["--task", "no/such/job.yaml"])
    assert execv == []
