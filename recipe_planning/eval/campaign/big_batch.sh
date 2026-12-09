#!/bin/bash
# Larger eval-rev2.1 batch (Jack, 2026-12-08: "use another model ... a much larger map of data", budget $4 total).
# Two agent models in the same harness (only the agent's decision model differs; request parser and recipe
# extractor stay on Haiku), all 12 reviewed cases + 8 regression cases, in rounds of 5 repeats so an early stop
# from the budget cap still leaves balanced data. The local ledger (RECIPE_MODEL_BUDGET_USD) refuses any call over
# the cap; each round also skips itself when less than MIN_LEFT dollars remain.
set -u
cd "$(dirname "$0")/../.."
PY=~/.venvs/recipe_agent/bin/python
export RECIPE_MODEL_BUDGET_USD=4.0
CAP=4.0
MIN_LEFT=0.35
HAIKU=anthropic/claude-haiku-5.5
DEEP=deepseek/deepseek-v4.1-flash

left() { python3 -c "
import json; s=sum(json.loads(l).get('cost_usd') or 0 for l in open('runs/model_spend.jsonl') if l.strip()); print(round($CAP-s,4))"; }

run() {  # model tag set experiment repeats arm
  local model=$1 tag=$2 set=$3 exp=$4 reps=$5 arm=${6:-agent}
  local l; l=$(left)
  if python3 -c "import sys; sys.exit(0 if $l >= $MIN_LEFT or '$arm' == 'baseline' else 1)"; then
    echo "=== $(date +%T) $tag $set $exp x$reps ($arm) left=\$$l"
    local ex=(); [ "$exp" != "-" ] && ex=(--experiment "$exp")
    local r out
    for r in $reps 3 2 1; do
      [ "$r" -gt "$reps" ] && continue
      out=$(RECIPE_AGENT_MODEL=$model $PY -m recipe_agent campaign run --set "$set" "${ex[@]}" --arm "$arm" \
        --repeats "$r" --label "big_${tag}" --approve-spend "$l" 2>&1)
      if echo "$out" | grep -q "below the worst-case estimate"; then echo "  x$r refused (worst case > \$$l)"; continue; fi
      echo "$out" | tail -3; break
    done
  else
    echo "=== $(date +%T) SKIP $tag $set $exp (left=\$$l < \$$MIN_LEFT)"
  fi
}

LANE=${1:-all}       # deepseek | haiku | all: the two model lanes can run in parallel (same ledger, same cap)
SKIP_FIRST=${2:-}    # "skip-first": the lane's first run is already done (restart after a driver change)
first=1
step() { if [ -n "$SKIP_FIRST" ] && [ $first = 1 ]; then first=0; echo "=== skip (already run): $*"; return; fi; first=0; run "$@"; }
for round in 1 2; do
  echo "##### round $round ($LANE)"
  if [ "$LANE" != haiku ]; then
    for exp in catalog_comparison agent_only injected_recovery; do step $DEEP deepseek fresh $exp 5; done
    step $DEEP deepseek regressions - 5
  fi
  if [ "$LANE" != deepseek ]; then
    step $HAIKU haiku regressions - 5
    [ $round = 1 ] && step $HAIKU baseline regressions - 1 baseline
    if [ $round = 1 ]; then      # the \$1 cap refused these in the earlier batch: bring them to 5 runs too
      step $HAIKU haiku fresh agent_only 4; step $HAIKU haiku fresh injected_recovery 4
    else
      for exp in catalog_comparison agent_only injected_recovery; do step $HAIKU haiku fresh $exp 5; done
    fi
  fi
done
echo "##### done ($LANE); left=\$$(left)"
