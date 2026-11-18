#!/bin/sh
set -eu

if [ "${FRANKA_SKIP_CPUFREQ:-0}" != "1" ]; then
    sudo cpufreq-set -c 1 -g "performance"
fi

exec chrt -rr 99 taskset 0x2 ./build/sai_franka_robot_redis_driver default_config.xml

