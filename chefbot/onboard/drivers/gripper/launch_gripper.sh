#!/usr/bin/env bash
# ChefBot's gripper driver, kept running: a driver that exits (the hand's connection lost) is started again after
# 2 s; the restart doesn't home or open the hand (gripper.cpp), so what it holds stays held. launch.sh runs this.
#   launch_gripper.sh [--home]     --home: home it on (only) the first start, even when it needn't
D="$(cd "$(dirname "$0")" && pwd)"
BIN="$D/build/chefbot_gripper_driver"
[[ -x "$BIN" ]] || { echo "not built: $D/build.sh" >&2; exit 1; }
sudo -n cpufreq-set -c 2 -g performance 2>/dev/null || true  # (launch.sh asked for sudo once; OpenSai's does the same)
RT=(); chrt -rr 99 true 2>/dev/null && RT=(chrt -rr 99)
first=("$@")
trap 'kill -TERM "$child" 2>/dev/null; wait "$child" 2>/dev/null; exit 0' TERM INT
while true; do
	"${RT[@]}" taskset 0x3 "$BIN" default_config.xml "${first[@]}" &
	child=$!
	wait "$child"
	rc=$?
	first=()
	echo "=== [$(date +%H:%M:%S)] the gripper driver exited ($rc): starting it again in 2 s (no homing) ===" >&2
	sleep 2
done
