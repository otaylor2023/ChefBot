# ChefBot's Franka arm driver

A copy of OpenSai's Franka redis driver (`~/OpenSai/drivers/FrankaPanda/redis_driver`, OpenSai 06a52b3: `main.cpp`,
its headers, `launch_driver.sh`, `safe_launch_driver.sh`, the config), changed only to publish Franka's own estimates of
the external force on the arm, for skills that pull and push (a fridge door through a caged handle):

| Redis key | What (libfranka `RobotState`) |
|---|---|
| `opensai::sensors::FrankaRobot::tau_ext_hat_filtered` | the external torque on each joint (Nm), filtered |
| `opensai::sensors::FrankaRobot::O_F_ext_hat_K` | the external wrench on the end effector in the base frame, [fx, fy, fz, mx, my, mz] (N, Nm) |
| `opensai::sensors::FrankaRobot::K_F_ext_hat_K` | the same in the stiffness (end-effector) frame |

They are model-based estimates from the joint torque sensors (a few N at slow speeds). **The sign:** on this FR3,
`O_F_ext_hat_K` is the wrench the hand exerts on the world, not the one on it (2026-11-18: pushing the hand toward the
fridge, +x, read fx about -10 N); ChefBot's robot layer negates it, so a skill's `ee_wrench_root` / `ee_wrench_odom`
are the wrench on the hand. At rest it reads a few N (the payload model's error): take a baseline before using it. The 1 kHz control callback only
copies them into its sensor snapshot; the Redis thread writes them every 10th cycle (100 Hz), so the real-time loop
does no extra I/O (OpenSai's earlier `tau_ext_hat_filtered` write, from inside the callback, is commented out there).

The executable keeps OpenSai's name, `sai_franka_robot_redis_driver`: `onboard/bringup/launch.sh` starts this copy when
it is built (`bash chefbot/onboard/drivers/franka/build.sh`, on the robot), else OpenSai's, and stops either by that name.
