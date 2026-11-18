#!/bin/sh
#
# Safe Franka Redis cleanup + driver launcher.
#
# Usage from this directory:
#   sh safe_launch_driver.sh
#
# Or, if the Franka driver is already running and publishing joint_positions:
#   sh safe_launch_driver.sh --cleanup-only
#
# This script clears stale high-level goals/torques from previous arm-control
# runs, waits for live joint sensors, then seeds joint_controller's goal to the
# measured joints so starting OpenSai/controller does not chase an old target.

set -eu

ROBOT_NAME="${ROBOT_NAME:-FrankaRobot}"
REDIS_HOST="${REDIS_HOST:-localhost}"
REDIS_PORT="${REDIS_PORT:-6379}"
REDIS_CLI="${REDIS_CLI:-redis-cli}"
BALL_RIGID_BODY_ID="${BALL_RIGID_BODY_ID:-1}"
WAIT_JOINTS_S="${WAIT_JOINTS_S:-15}"
SAFE_HOLD_HZ="${SAFE_HOLD_HZ:-20}"

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

ACTIVE_CONTROLLER="opensai::controllers::${ROBOT_NAME}::active_controller_name"
JOINT_GOAL="opensai::controllers::${ROBOT_NAME}::joint_controller::joint_task::goal_position"
JOINT_GOAL_VEL="opensai::controllers::${ROBOT_NAME}::joint_controller::joint_task::goal_velocity"
JOINT_GOAL_ACC="opensai::controllers::${ROBOT_NAME}::joint_controller::joint_task::goal_acceleration"
SENSOR_JOINTS="opensai::sensors::${ROBOT_NAME}::joint_positions"
COMMAND_TORQUES="opensai::commands::${ROBOT_NAME}::control_torques"
CART_PREFIX="opensai::controllers::${ROBOT_NAME}::cartesian_controller::cartesian_task"

redis_cmd() {
    "$REDIS_CLI" -h "$REDIS_HOST" -p "$REDIS_PORT" "$@"
}

log() {
    printf '%s\n' "[safe-launch] $*"
}

die() {
    printf '%s\n' "[safe-launch] ERROR: $*" >&2
    exit 1
}

usage() {
    cat <<EOF
Usage:
  sh safe_launch_driver.sh
      Start ./launch_driver.sh, wait for live joints, then seed safe Redis hold.

  sh safe_launch_driver.sh --cleanup-only
      Do only the Redis cleanup/hold seeding. Use this when the driver is
      already running and publishing ${SENSOR_JOINTS}.

  sh safe_launch_driver.sh --hold-loop
      Cleanup once, then continuously seed joint_controller's goal to measured
      joints. Use while starting OpenSai after a reflex abort to suppress stale
      goal/controller startup transients.

Environment:
  ROBOT_NAME=${ROBOT_NAME}
  REDIS_HOST=${REDIS_HOST}
  REDIS_PORT=${REDIS_PORT}
  BALL_RIGID_BODY_ID=${BALL_RIGID_BODY_ID}
  WAIT_JOINTS_S=${WAIT_JOINTS_S}
  SAFE_HOLD_HZ=${SAFE_HOLD_HZ}
EOF
}

wait_for_joints() {
    i=0
    while [ "$i" -lt "$WAIT_JOINTS_S" ]; do
        q=$(redis_cmd --raw GET "$SENSOR_JOINTS" 2>/dev/null || true)
        if [ -n "$q" ]; then
            printf '%s\n' "$q"
            return 0
        fi
        sleep 1
        i=$((i + 1))
    done
    return 1
}

cleanup_and_seed_hold() {
    redis_cmd PING >/dev/null 2>&1 || die "Redis is not reachable at ${REDIS_HOST}:${REDIS_PORT}"

    log "clearing stale torque command"
    redis_cmd SET "$COMMAND_TORQUES" '[0,0,0,0,0,0,0]' >/dev/null

    log "deleting stale cartesian task goals"
    redis_cmd DEL \
        "${CART_PREFIX}::goal_position" \
        "${CART_PREFIX}::goal_orientation" \
        "${CART_PREFIX}::goal_linear_velocity" \
        "${CART_PREFIX}::goal_angular_velocity" \
        "${CART_PREFIX}::goal_linear_acceleration" \
        "${CART_PREFIX}::goal_angular_acceleration" \
        "${CART_PREFIX}::desired_force" \
        "${CART_PREFIX}::desired_moment" \
        >/dev/null

    log "deleting stale sports_bot command/FSM/ball-trigger keys"
    redis_cmd DEL \
        "sports_bot::cmd::racket::goal_position" \
        "sports_bot::cmd::racket::goal_orientation" \
        "sports_bot::cmd::racket::goal_linear_velocity" \
        "sports_bot::cmd::base::goal_pose" \
        "sports_bot::fsm::state" \
        "sports_bot::fsm::request" \
        "sports_bot::sim::ball::launch_counter" \
        "sports_bot::sim::ball::launch_pose" \
        "sports_bot::sim::ball::launch_velocity" \
        "sai2::optitrack::rigid_body_pos::${BALL_RIGID_BODY_ID}" \
        "sai2::optitrack::rigid_body_ori::${BALL_RIGID_BODY_ID}" \
        >/dev/null

    log "waiting up to ${WAIT_JOINTS_S}s for live joints: ${SENSOR_JOINTS}"
    q=$(wait_for_joints) || die "no live joint_positions found; leave driver running and retry: sh $0 --cleanup-only"

    log "seeding joint_controller goal to measured joints"
    redis_cmd SET "$JOINT_GOAL" "$q" >/dev/null
    redis_cmd SET "$JOINT_GOAL_VEL" '[0,0,0,0,0,0,0]' >/dev/null
    redis_cmd SET "$JOINT_GOAL_ACC" '[0,0,0,0,0,0,0]' >/dev/null
    redis_cmd SET "$ACTIVE_CONTROLLER" 'joint_controller' >/dev/null

    log "safe hold is armed"
    log "active_controller=$(redis_cmd --raw GET "$ACTIVE_CONTROLLER" 2>/dev/null || true)"
    log "joint_goal=$(redis_cmd --raw GET "$JOINT_GOAL" 2>/dev/null || true)"
    log "control_torques=$(redis_cmd --raw GET "$COMMAND_TORQUES" 2>/dev/null || true)"
}

seed_joint_hold_once() {
    q=$(redis_cmd --raw GET "$SENSOR_JOINTS" 2>/dev/null || true)
    if [ -z "$q" ]; then
        return 1
    fi
    redis_cmd SET "$JOINT_GOAL" "$q" >/dev/null
    redis_cmd SET "$JOINT_GOAL_VEL" '[0,0,0,0,0,0,0]' >/dev/null
    redis_cmd SET "$JOINT_GOAL_ACC" '[0,0,0,0,0,0,0]' >/dev/null
    redis_cmd SET "$ACTIVE_CONTROLLER" 'joint_controller' >/dev/null
    return 0
}

hold_loop() {
    cleanup_and_seed_hold
    period=$(awk -v hz="$SAFE_HOLD_HZ" 'BEGIN { printf "%.4f", 1.0 / hz }')
    log "safe hold loop running at ${SAFE_HOLD_HZ} Hz; Ctrl-C once OpenSai is stable"
    while true; do
        seed_joint_hold_once || true
        sleep "$period"
    done
}

CLEANUP_ONLY=0
HOLD_LOOP=0
case "${1:-}" in
    "")
        ;;
    "--cleanup-only")
        CLEANUP_ONLY=1
        ;;
    "--hold-loop")
        HOLD_LOOP=1
        ;;
    "-h"|"--help")
        usage
        exit 0
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

if [ "$CLEANUP_ONLY" -eq 1 ]; then
    cleanup_and_seed_hold
    exit 0
fi

if [ "$HOLD_LOOP" -eq 1 ]; then
    hold_loop
    exit 0
fi

if [ ! -f "${SCRIPT_DIR}/launch_driver.sh" ]; then
    die "cannot find ${SCRIPT_DIR}/launch_driver.sh"
fi

log "starting Franka driver: ${SCRIPT_DIR}/launch_driver.sh"
(
    cd "$SCRIPT_DIR"
    sh launch_driver.sh
) &
DRIVER_PID=$!

cleanup_and_seed_hold

log "driver is still running in foreground via this wrapper, pid=${DRIVER_PID}"
wait "$DRIVER_PID"
