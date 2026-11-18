#!/bin/bash
# Build ChefBot's Franka arm driver on the robot (OpenSai's libfranka: OPENSAI_DIR, default ~/OpenSai).
#   bash chefbot/onboard/drivers/franka/build.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DOPENSAI_DIR="${OPENSAI_DIR:-$HOME/OpenSai}" >/dev/null
make -j4 2>&1 | tail -3
ls -la sai_franka_robot_redis_driver
