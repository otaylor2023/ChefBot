"""The RoboCasa cooking benchmark: a spec (recipes x scenes x seeds x conditions), its runner, metrics and report.

    variants.py   a job moved to another layout / style, with distractors or a hidden ingredient
    spec.py       the benchmark spec (YAML) and its expansion into runs
    scenes.py     the free dry run: build each scene, check its objects spawn and are reachable
    metrics.py    success, partial credit, pass^k, totals; re-scoring past runs
    runner.py     runs the spec under a total budget, exports each run to Harbor, writes the report

The command line is chefbot/scripts/bench.py.
"""
