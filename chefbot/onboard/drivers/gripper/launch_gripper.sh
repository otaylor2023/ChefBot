#!/usr/bin/env bash
# ChefBot's gripper driver, kept running: a driver that exits (the hand's connection lost, a pkill of it) is started
# again after 2 s; the restart doesn't home or open the hand (gripper.cpp), so what it holds stays held. launch.sh
# runs this. SIGUSR1 (launch.sh stopping everything, Ctrl-C included: a background job of a script ignores SIGINT,
# and bash can't trap a signal ignored at its start) or SIGINT (run by hand) stops the driver with SIGINT: it releases
# the hand. SIGTERM stops it with SIGTERM: the hand is left as it is.
#   launch_gripper.sh [--home]     --home: home it on (only) the first start, even when it needn't
D="$(cd "$(dirname "$0")" && pwd)"
BIN="$D/build/chefbot_gripper_driver"
[[ -x "$BIN" ]] || { echo "not built: $D/build.sh" >&2; exit 1; }
sudo -n cpufreq-set -c 2 -g performance 2>/dev/null || true  # (launch.sh asked for sudo once; OpenSai's does the same)
# Not real-time: the hand's commands take half a second and more, and at real-time priority 99 this driver starved the
# arm driver and then the kernel (2026-11-18: "sched: RT throttling activated", the network and shells froze, the NUC
# restarted three times). An ordinary process (a negative nice needs root).
RT=()
first=("$@")
trap 'kill -INT "$child" 2>/dev/null; wait "$child" 2>/dev/null; exit 0' INT USR1
trap 'kill -TERM "$child" 2>/dev/null; wait "$child" 2>/dev/null; exit 0' TERM
while true; do
	# CPU 2 only: not CPU 1, where the arm driver runs at the same real-time priority (launch_driver.sh: sharing it
	# starved the arm driver of its 1 kHz packets, 2026-11-18, communication_constraints_violation, 3 starts), and not
	# CPU 0, the kernel's housekeeping CPU (pinned there, the network and shells froze, 2026-11-18)
	"${RT[@]}" taskset 0x4 "$BIN" default_config.xml "${first[@]}" &
	child=$!
	wait "$child"
	rc=$?
	first=(--restart)  # a restart never homes (the hand may be holding something)
	echo "=== [$(date +%H:%M:%S)] the gripper driver exited ($rc): starting it again in 2 s (no homing) ===" >&2
	sleep 2
done
