#!/usr/bin/env bash
# Build ChefBot's gripper driver on the robot computer: build/chefbot_gripper_driver (OPENSAI_DRIVER_DIR: OpenSai's
# FrankaPanda redis_driver folder, default ~/OpenSai/drivers/FrankaPanda/redis_driver).
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
cmake -S "$D" -B "$D/build" ${OPENSAI_DRIVER_DIR:+-DOPENSAI_DRIVER_DIR="$OPENSAI_DRIVER_DIR"} >/dev/null
cmake --build "$D/build" -j4
echo "built $D/build/chefbot_gripper_driver"
