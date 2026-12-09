#!/bin/bash
# big_batch2: the rest of the larger eval-rev2.1 batch (Jack, 2026-12-08, $4 total), fixing big_batch.sh:
#   - an empty argument array crashed under `set -u` on macOS bash 3.2 (every regressions run);
#   - approving exactly the remaining budget failed the cap check while the other lane was spending.
# Lanes: deepseek = every DeepSeek run still missing; reg = Haiku and baseline regression runs.
# The local ledger (RECIPE_MODEL_BUDGET_USD) refuses any model call over the cap.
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

run() {  # model tag set experiment repeats [arm]
  local model=$1 tag=$2 set=$3 exp=$4 reps=$5 arm=${6:-agent}
  local l
  l=$(python3 -c "print(max(round($(left) - 0.10, 4), 0))")
  if python3 -c "import sys; sys.exit(0 if $l >= $MIN_LEFT or '$arm' == 'baseline' else 1)"; then
    echo "=== $(date +%T) $tag $set $exp x$reps ($arm) approve=\$$l"
    local args=(campaign run --set "$set" --arm "$arm" --label "big_${tag}" --approve-spend "$l")
    if [ "$exp" != "-" ]; then args+=(--experiment "$exp"); fi
    local r out
    for r in $reps 3 2 1; do
      if [ "$r" -gt "$reps" ]; then continue; fi
      out=$(RECIPE_AGENT_MODEL=$model $PY -m recipe_agent "${args[@]}" --repeats "$r" 2>&1)
      if echo "$out" | grep -q "below the worst-case estimate\|would pass the ledger cap"; then
        echo "  x$r refused: $(echo "$out" | tail -1)"; continue
      fi
      echo "$out" | tail -3; break
    done
  else
    echo "=== $(date +%T) SKIP $tag $set $exp (approve=\$$l < \$$MIN_LEFT)"
  fi
}

LANE=$1
for round in 1 2; do
  echo "##### round $round ($LANE)"
  if [ "$LANE" = deepseek ]; then
    if [ $round = 2 ]; then run $DEEP deepseek fresh catalog_comparison 5; fi
    run $DEEP deepseek fresh agent_only 5
    run $DEEP deepseek fresh injected_recovery 5
    run $DEEP deepseek regressions - 5
  else
    if [ $round = 1 ]; then run $HAIKU baseline regressions - 1 baseline; fi
    run $HAIKU haiku regressions - 5
  fi
done
echo "##### done ($LANE); left=\$$(left)"
