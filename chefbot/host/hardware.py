"""The hardware interface: what the robot layer (chefbot/host/layer.py) needs underneath it, on the real robot or in a
simulator. It is chefbot.interface.env.Env, with the meanings the real drivers give each call; a simulator's backend
emulates the drivers, not the robot software (which is the layer's, unchanged).

Required (Env):

    get_state() -> EnvState     time: the hardware's clock (s; monotonic on the robot, simulated time in a sim).
                                base_pose: the base driver's odometry (its own frame; the frame of base targets).
                                localization: the external localizer's reading (mocap) if the robot has one, else None.
                                arm_q / arm_qd: measured. gripper_width: measured, between the fingers.
    set_arm_joint_targets(q)    a joint goal to the arm's joint controller: OpenSai's joint_controller (a jerk-limited
                                OTG at 0.5 rad/s on joints 1-4, then kp/kv impedance; chefbot/host/opensai.py).
    set_base_target(pose, max_vel) -> True
                                a fresh goal in odometry to the hb1 base driver, its speed max_vel (x, y, yaw) as one
                                scale of the driver's cap (robot_io.base_scale); the driver drops a goal not refreshed
                                within its 0.3 s command timeout and brakes (chefbot/host/hb1.py). False: this hardware
                                has no base driver (the controller then drives by velocity).
    set_base_velocity(vx, vy, vyaw, frame)
                                zero: hb1::stop (brake at the brake acceleration, hold). Non-zero: RealEnv's (a goal
                                0.5 s ahead); the layer's controller never sends one to a base that takes targets.
    set_gripper(closed)         the Franka Hand: a grasp at the default speed and force, or a move to full width
    gripper_move(width, speed)  libfranka's move (pushes up to 70 N if stopped short)
    gripper_grasp(speed, force) libfranka's grasp (then holds `force`, 0.1 .. 70 N)
    wait_for_next_tick(dt)      the robot runs dt on: sleep on the wall clock (real), step physics (a stepped sim)
    close()

A command the hardware refuses raises CommandRefused (the robot layer then faults), as the onboard server's refusals do.

Optional:

    arm_frozen_s() -> float     how long the arm's joints have not changed (the arm driver gone: a fault past 0.5 s);
                                RealEnv gives it through raw_state()["arm_frozen_s"]. A sim that never loses its
                                driver leaves it out.
    gripper_last_command() -> dict | None
                                the gripper's last command as the hardware holds it ({kind: grasp, speed_mps,
                                force_n} or {kind: move, width_m, speed_mps}; on the robot the driver's Redis keys,
                                whoever wrote them): a run starts from it (CommandGuard.reset_gripper), so nothing is
                                re-sent between runs. None or absent: unknown (the run's first open/closed is sent).
    gripper_status() -> dict | None
                                the gripper command's state and result ({busy, result, error}; result reached |
                                stopped_short | held | empty | refused, embodiments/grippers/franka_hand_behavior.yaml):
                                the real driver's keys, the sim's hand the same. None or absent: not reported.
    state_age() -> float        how old the latest state is (a real-time link's; the real host's control thread
                                waits out a late state and faults past 3 s).
    camera_mounts / get_camera_rgbd(name)
                                the cameras: RGBD with cam_to_world in odometry (the layer adds cam_to_root).

Two ways a simulator can provide this:
  - a backend under the layer (this interface, in-process): the MuJoCo FR3 (agentic-skills-exploration
    sim/robots/fr3.py FR3Env). Time is stepped: as fast as the physics runs, nothing waits on the wall clock.
  - driver-level emulation behind the real onboard server (onboard/sim.py's SimRobot pattern): the simulator writes and
    reads the drivers' Redis keys (onboard/keys.py) in a FakeRedis and serves camera frames; RealEnv over the websocket
    is the hardware, so the onboard server, its watchdog and RealHost's control thread run too. Real time only.
Either way the emulations of the drivers are the same code: opensai.JointController, hb1.BaseDriver (and the Franka
Hand's driver: agentic-skills-exploration robots/fr3/hand.py). docs/robot_layer.md compares the two.
"""

from __future__ import annotations

from chefbot.interface.env import Env as Hardware  # noqa: F401  (the interface, as a name)


class CommandRefused(RuntimeError):
    """The hardware refused a command: on the robot the onboard server's error reply (robot_io raised: a base target
    without a live base driver is NotLocalized), "<op>: <exception>: <why>"; a simulator refuses the same commands
    with the same words. Raised from a command, it halts the robot layer (RobotFault "robot halted: ...")."""
