#!/usr/bin/env bash
# Repeated real picks with put-back: N runs of pick_up/gemini_ready_v1 on OBJECT, each from --ready, a line per run in
# runs/bench/<time>.tsv (run folder, start / end unix time, ok, reason, width, tries). Stops at the first error.
#   chefbot/scripts/pick_bench.sh N "OBJECT" [extra run_real args...]
set -uo pipefail
cd "$(dirname "$0")/../.."
N="$1"; OBJ="$2"; shift 2
set -a; . ../.env; set +a
mkdir -p runs/bench; OUT="runs/bench/$(date +%m%d-%H%M%S).tsv"
echo -e "run\tstart\tend\tok\treason\twidth_mm\ttries" > "$OUT"
for i in $(seq 1 "$N"); do
	before=$(ls -t runs/real | head -1)
	for k in 1 2 3 4 5; do  # the server lets one client in; the last run's goodbye can take a moment to land
		t0=$(date +%s)
		~/.venvs/chefbot_host/bin/python -m chefbot.runtime.run_real --skill pick_up/gemini_ready_v1 --arg object="$OBJ" \
			--arg travel_mps=0.08 --arg descend_mps=0.03 --arg weigh_s=4 --arg put_back=true --speed normal --ready "$@" > /tmp/bench_run.log 2>&1
		rc=$?; t1=$(date +%s)
		grep -q "another client is connected" /tmp/bench_run.log || break
		sleep 2
	done
	d=runs/real/$(ls -t runs/real | head -1)
	if [[ "$(basename $d)" == "$before" ]]; then echo "run $i: no new run folder"; tail -5 /tmp/bench_run.log; break; fi
	line=$(~/.venvs/chefbot_host/bin/python -c "
import json,sys; r=json.load(open('$d/result.json')); x=r.get('returned') or {}
print('\t'.join(str(v) for v in [x.get('ok'), x.get('reason', r.get('end')), round((x.get('width_m') or 0)*1000,1), json.dumps(x.get('tries'))]))" 2>/dev/null || echo -e "None\tno result\t\t")
	echo -e "$(basename $d)\t$t0\t$t1\t$line" | tee -a "$OUT"
	if [[ $rc -ne 0 ]] || grep -q -E "SafetyStop|halted" /tmp/bench_run.log; then echo "stopped: run $i ended badly (see /tmp/bench_run.log)"; tail -5 /tmp/bench_run.log; break; fi
	sleep 3
done
echo "table: $OUT"
