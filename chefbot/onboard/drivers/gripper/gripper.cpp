// Copyright (c) 2017 Franka Emika GmbH
// Use of this source code is governed by the Apache-2.0 license, see LICENSE
//
// ChefBot's Franka Hand driver: OpenSai's drivers/FrankaPanda/redis_driver/gripper.cpp (OpenSai 06a52b3, same Redis
// keys and config), changed so that a refused command or a restart never moves the fingers on its own
// (chefbot/onboard/drivers/gripper/README.md):
//   - a command libfranka refuses (franka::CommandException, "Command failed!") is reported (stdout and the
//     gripper::error key) and dropped: the driver keeps running, the hand as it was. OpenSai's exits on it, and
//     launch.sh then stopped the whole robot (2026-11-11, a demonstration cut off at 69 s).
//   - starting, it homes the hand (a full open and close) only when the hand doesn't know its max width yet (after a
//     power cycle), and only then opens it; otherwise it keeps the fingers where they are and takes the last command
//     already in Redis as its current one without executing it: a restart doesn't drop what the hand holds.
//   - a lost connection to the hand still ends the driver (launch_gripper.sh restarts it, without homing).
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <exception>
#include <functional>
#include <iostream>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <thread>

#include <Eigen/Core>

#include <franka/exception.h>
#include <franka/gripper.h>

#include "SaiFrankaRedisClientLocal.h"
#include "SaiFrankaDriverConfig.h"

// - gripper
std::string GRIPPER_MODE_KEY; // m for move, g for grasp, h to re-home (then open)
std::string GRIPPER_MAX_WIDTH_KEY;
std::string GRIPPER_CURRENT_WIDTH_KEY;
std::string GRIPPER_DESIRED_WIDTH_KEY;
std::string GRIPPER_DESIRED_SPEED_KEY;
std::string GRIPPER_DESIRED_FORCE_KEY;
std::string GRIPPER_GRASP_SUCCESS_KEY;
std::string GRIPPER_READY_KEY;
std::string GRIPPER_HOMED_KEY;
std::string GRIPPER_ERROR_KEY;  // "<unix time> <mode> <width> <what>" of the last refused command (ChefBot)
// ChefBot: the command's state and result, as chefbot/embodiments/grippers/franka_hand_behavior.yaml defines them (the
// sims' hand gives the same): busy "1" while a command runs ("0" when it ended); result reached | stopped_short (a
// move), held | empty (a grasp), refused. Whoever writes a command sets busy "1" and result "" with it.
std::string GRIPPER_BUSY_KEY;
std::string GRIPPER_RESULT_KEY;

// Minimum finger width (m) after a force-close for an object to count as
// "held". libfranka's grasp() returns true even on an empty full-close given
// the wide epsilon window below, so we AND it with this width check: an empty
// close ends near 0 m, while a held object keeps the fingers apart.
const double GRIPPER_GRASP_MIN_WIDTH = 0.003;  // franka_hand_behavior.yaml held_min_width_m
// A move that ends this close to its width reached it (franka_hand_behavior.yaml reached_tol_m).
const double GRIPPER_REACHED_TOL = 0.0015;
// Published to GRIPPER_GRASP_SUCCESS_KEY while a grasp is in flight.
const char* GRIPPER_GRASP_PENDING = "pending";
// Tolerance (m) on the desired-width-over-max saturation check. std::to_string
// rounds max_width UP at 6 decimals, so writing it back reads as fractionally
// over max and re-triggers the saturation warning every loop. A small slack
// stops that spam without letting genuinely-too-wide commands through.
const double GRIPPER_MAX_WIDTH_SLACK = 1e-3;

struct GripperRedisExchangeData {
  double current_width = 0.0;
  double max_width = 0.0;
  double desired_width = 0.0;
  double desired_speed = 0.0;
  double desired_force = 0.0;
  std::string mode = "m";
  std::string grasp_success = "0";
  int homed_update = -1;
  bool has_state = false;
  std::string error;
  bool error_write_requested = false;
  std::string busy = "0";
  std::string result = "";
  bool status_write_requested = false;
};

volatile std::sig_atomic_t runloop = 0;
// SIGINT (Ctrl-C, launch.sh stopping everything): end and release the hand (stop()). SIGTERM (a restart, a pkill of
// this driver alone): end and leave the hand as it is, holding what it holds (ChefBot).
volatile std::sig_atomic_t release_on_exit = 0;
void sighandler(int sig){runloop = 0; if (sig == SIGINT) release_on_exit = 1;}
unsigned long long counter = 0;

std::atomic<int> begin_move_flag(1);
// std::mutex mtx;
// bool flag_blocking_call_executed = false;
auto start_time = std::chrono::high_resolution_clock::now();
void stopGripper(franka::Gripper& gripper) {
  while(1) {
    // std::lock_guard<std::mutex> lock(mtx);
    int local_begin_move_flag = begin_move_flag.load();
    std::cout << local_begin_move_flag << "\n";
    if (local_begin_move_flag) {
      // std::cout << "reset start time\n";
      start_time = std::chrono::high_resolution_clock::now();
      begin_move_flag.store(0);
    }
    auto end_time = std::chrono::high_resolution_clock::now();  
    std::chrono::duration<double> duration = end_time - start_time;
    double elapsed_time = duration.count();
    std::cout << elapsed_time << "\n";
    if (elapsed_time > 5) {
      std::cout << "stopped gripper\n";
      gripper.stop(); 
      // begin_move_flag.store(0);
    }
  }
}

int main(int argc, char** argv) {

	std::string config_file = "default_config.xml";

    if (argc > 1) {
        config_file = argv[1];
    }
	std::string config_file_path = std::string(CONFIG_FOLDER) + "/" + config_file;

	Sai::Franka::DriverConfig config = Sai::Franka::loadConfig(config_file_path);
	std::string redis_prefix = config.redis_prefix.empty() ? "" : config.redis_prefix + "::";

  GRIPPER_MODE_KEY  = redis_prefix + config.robot_name + "::gripper::mode"; 
  GRIPPER_MAX_WIDTH_KEY  = redis_prefix + config.robot_name + "::gripper::max_width";
  GRIPPER_CURRENT_WIDTH_KEY  = redis_prefix + config.robot_name + "::gripper::current_width";
  GRIPPER_DESIRED_WIDTH_KEY  = redis_prefix + config.robot_name + "::gripper::desired_width";
  GRIPPER_DESIRED_SPEED_KEY  = redis_prefix + config.robot_name + "::gripper::desired_speed";
  GRIPPER_DESIRED_FORCE_KEY  = redis_prefix + config.robot_name + "::gripper::desired_force";   
  GRIPPER_GRASP_SUCCESS_KEY  = redis_prefix + config.robot_name + "::gripper::grasp_success";
  GRIPPER_HOMED_KEY          = redis_prefix + config.robot_name + "::gripper::homed";
  GRIPPER_READY_KEY          = redis_prefix + config.robot_name + "::gripper::ready";
  GRIPPER_ERROR_KEY          = redis_prefix + config.robot_name + "::gripper::error";
  GRIPPER_BUSY_KEY           = redis_prefix + config.robot_name + "::gripper::busy";
  GRIPPER_RESULT_KEY         = redis_prefix + config.robot_name + "::gripper::result";
  bool force_homing = false;
  bool never_home = false;  // --restart: launch_gripper.sh restarting it mid-run
  for (int i = 2; i < argc; ++i) {
    if (std::string(argv[i]) == "--home") force_homing = true;
    if (std::string(argv[i]) == "--restart") never_home = true;
  }

  // start redis client
  Sai::Franka::CDatabaseRedisClient redis_client;
  Sai::Franka::HiredisServerInfo info;
  info.hostname_ = "127.0.0.1";
  info.port_ = 6379;
  info.timeout_ = { 1, 500000 }; // 1.5 seconds
  redis_client = Sai::Franka::CDatabaseRedisClient();
  redis_client.serverIs(info);

  // set up signal handler
  signal(SIGABRT, &sighandler);
  signal(SIGTERM, &sighandler);
  signal(SIGINT, &sighandler);

  // setup variables for gripper control
  double gripper_desired_width, gripper_desired_width_tmp;
  double gripper_desired_speed, gripper_desired_speed_tmp;
  double gripper_desired_force, gripper_desired_force_tmp;
  double gripper_max_width;
  std::string gripper_mode = "m";
  std::string gripper_mode_tmp = "m";

  bool flag_command_changed = false;

  GripperRedisExchangeData redis_exchange_data;
  std::shared_mutex redis_exchange_mutex;
  std::atomic_bool redis_thread_running{false};
  std::atomic_bool redis_thread_failed{false};
  std::exception_ptr redis_thread_exception = nullptr;
  std::mutex redis_thread_exception_mutex;

  auto redis_transfer = [&]() {
    double local_current_width = 0.0;
    double local_max_width = 0.0;
    double local_desired_width = 0.0;
    double local_desired_speed = 0.0;
    double local_desired_force = 0.0;
    std::string local_mode = "m";
    std::string local_grasp_success = "0";
    std::string last_grasp_success_written;
    double last_max_width_written = -1.0;
    bool has_state = false;
    std::string local_error;
    bool error_write_requested = false;
    std::string local_busy, local_result;
    bool status_write_requested = false;

    try {
      while(redis_thread_running.load(std::memory_order_relaxed)) {
        int homed_update;
        {
          std::unique_lock<std::shared_mutex> lock(redis_exchange_mutex);
          homed_update = redis_exchange_data.homed_update;
          redis_exchange_data.homed_update = -1;
          has_state = redis_exchange_data.has_state;
          if(has_state) {
            local_current_width = redis_exchange_data.current_width;
            local_max_width = redis_exchange_data.max_width;
            local_grasp_success = redis_exchange_data.grasp_success;
          }
          error_write_requested = redis_exchange_data.error_write_requested;
          local_error = redis_exchange_data.error;
          redis_exchange_data.error_write_requested = false;
          status_write_requested = redis_exchange_data.status_write_requested;
          local_busy = redis_exchange_data.busy;
          local_result = redis_exchange_data.result;
          redis_exchange_data.status_write_requested = false;
        }

        if(!has_state) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }

        redis_client.setCommandIs(GRIPPER_CURRENT_WIDTH_KEY, std::to_string(local_current_width));
        if(local_max_width != last_max_width_written) {  // a re-homing (mode "h") changes it
          redis_client.setCommandIs(GRIPPER_MAX_WIDTH_KEY, std::to_string(local_max_width));
          last_max_width_written = local_max_width;
        }
        if(local_grasp_success != last_grasp_success_written) {
          redis_client.setCommandIs(GRIPPER_GRASP_SUCCESS_KEY, local_grasp_success);
          last_grasp_success_written = local_grasp_success;
        }
        if(error_write_requested) {
          redis_client.setCommandIs(GRIPPER_ERROR_KEY, local_error);
        }
        if (homed_update >= 0) redis_client.setCommandIs(GRIPPER_HOMED_KEY, std::to_string(homed_update));
        if(status_write_requested) {  // the result first: a reader that sees busy "0" sees this command's result
          redis_client.setCommandIs(GRIPPER_RESULT_KEY, local_result);
          redis_client.setCommandIs(GRIPPER_BUSY_KEY, local_busy);
        }

        redis_client.getCommandIs(GRIPPER_DESIRED_WIDTH_KEY, local_desired_width);
        redis_client.getCommandIs(GRIPPER_DESIRED_SPEED_KEY, local_desired_speed);
        redis_client.getCommandIs(GRIPPER_DESIRED_FORCE_KEY, local_desired_force);
        redis_client.getCommandIs(GRIPPER_MODE_KEY, local_mode);

        if(local_desired_width > local_max_width) {
          if(local_desired_width > local_max_width + GRIPPER_MAX_WIDTH_SLACK) {
            std::cout << "WARNING : Desired gripper width higher than max width. saturating to max width\n" << std::endl;
          }
          local_desired_width = local_max_width;
          redis_client.setCommandIs(GRIPPER_DESIRED_WIDTH_KEY, std::to_string(local_max_width));
        }
        if(local_desired_width < 0) {
          local_desired_width = 0.0;
          redis_client.setCommandIs(GRIPPER_DESIRED_WIDTH_KEY, std::to_string(0.0));
          std::cout << "WARNING : Desired gripper width lower than 0. saturating to min (0.0)\n" << std::endl;
        }
        if(local_desired_speed < 0) {
          local_desired_speed = 0.01;
          redis_client.setCommandIs(GRIPPER_DESIRED_SPEED_KEY, std::to_string(local_desired_speed));
          std::cout << "WARNING : Desired gripper speed lower than 0. saturating to min (0.01)\n" << std::endl;
        }
        if(local_desired_force < 0) {
          local_desired_force = 0.1;
          redis_client.setCommandIs(GRIPPER_DESIRED_FORCE_KEY, std::to_string(local_desired_force));
          std::cout << "WARNING : Desired gripper force lower than 0. saturating to min (0.1)\n" << std::endl;
        }

        {
          std::unique_lock<std::shared_mutex> lock(redis_exchange_mutex);
          redis_exchange_data.desired_width = local_desired_width;
          redis_exchange_data.desired_speed = local_desired_speed;
          redis_exchange_data.desired_force = local_desired_force;
          redis_exchange_data.mode = local_mode;
        }
        // 1 kHz is plenty: without a pause this thread spun on Redis round trips, at the driver's real-time priority
        // 99, ~100% of a CPU; pinned to CPU 0 it starved the kernel's own work there, and the network and shells
        // froze (2026-11-18)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(redis_thread_exception_mutex);
        redis_thread_exception = std::current_exception();
      }
      redis_thread_failed.store(true, std::memory_order_relaxed);
      redis_thread_running.store(false, std::memory_order_relaxed);
    }
  };

  std::thread redis_thread;

  auto setStatus = [&](const std::string& busy, const std::string& result) {
    std::unique_lock<std::shared_mutex> lock(redis_exchange_mutex);
    redis_exchange_data.busy = busy;
    redis_exchange_data.result = result;
    redis_exchange_data.status_write_requested = true;
  };

  auto stopRedisThread = [&]() {
    redis_thread_running.store(false, std::memory_order_relaxed);
    if(redis_thread.joinable()) {
      redis_thread.join();
    }
  };

  try {
    // connect to gripper
    franka::Gripper gripper(config.robot_ip);

    // setup stop thread 
    begin_move_flag.store(0);
    // std::thread stopGripperThread(stopGripper, std::ref(gripper));

    // create timer
    auto start_time = std::chrono::high_resolution_clock::now();

    // Publish "not ready" before the slow homing + startup init below. Homing
    // takes ~10 s, during which the init resets the command keys — any command
    // a client writes in that window would be silently wiped, leaving the
    // gripper open and unresponsive to the client's first grasp. Clients wait
    // for this to flip to "1" before issuing commands.
    redis_client.setCommandIs(GRIPPER_READY_KEY, "0");

    // Home the gripper (a full open and close) only when it needs it: libfranka
    // reports max_width 0 until the hand has been homed since its power-up.
    // Homed already (a restart of this driver), the fingers stay where they are.
    franka::GripperState gripper_state = gripper.readOnce();
    bool width_measured = gripper_state.max_width > 0.0;
    bool homed = false;
    if (never_home && !(gripper_state.max_width > 0.0)) {
      // A restart mid-run never homes: homing is a full open and close, and the hand may be holding something (2026-11-18:
      // the hand dropped its connection during a pull, came back unhomed, and the restart homed it around the handle:
      // its widest became 6.4 cm). Assume the stock hand's widest; the i key re-homes when the hand is empty.
      std::cout << "the hand isn't homed, but this is a restart: NOT homing (assuming max width 0.078; press i in "
                   "launch.sh to home it, the hand empty)" << std::endl;
      gripper_state.max_width = 0.078;
    }
    if (force_homing || !(gripper_state.max_width > 0.0)) {
      std::cout << "homing the gripper (max width " << gripper_state.max_width << ")" << std::endl;
      if (!gripper.homing()) throw std::runtime_error("startup gripper homing failed");
      homed = true;
      gripper_state = gripper.readOnce();
      width_measured = gripper_state.max_width > 0.0;
      if (!width_measured) throw std::runtime_error("no measured width after homing");
    }
    redis_client.setCommandIs(GRIPPER_HOMED_KEY, width_measured ? "1" : "0");
    gripper_max_width = gripper_state.max_width;
    redis_client.setCommandIs(GRIPPER_MAX_WIDTH_KEY, std::to_string(gripper_max_width));

    gripper_desired_speed = 0.1;
    gripper_desired_force = 50.0;
    std::string grasp_success = "0";
    if (homed) {  // as OpenSai's: open, a move to the max width
      gripper_desired_width = gripper_state.max_width;
      gripper.move(gripper_desired_width, gripper_desired_speed);
    } else if (!width_measured) {
      // An unhomed reconnect invalidates the previous move. Seed the command
      // latch only: no motion until a client explicitly requests it.
      gripper_mode = "idle";
      gripper_desired_width = 0.0;
      grasp_success = gripper_state.is_grasped ? "1" : "0";
    } else {
      // Not homed now: the hand may be holding something. Take the command in
      // Redis (the last one sent, whoever sent it) as the current one, without
      // executing it, so nothing moves and the next command is the first that does.
      gripper_desired_width = gripper_state.width;
      try {
        std::string m;
        double w, v, f;
        redis_client.getCommandIs(GRIPPER_MODE_KEY, m);
        redis_client.getCommandIs(GRIPPER_DESIRED_WIDTH_KEY, w);
        redis_client.getCommandIs(GRIPPER_DESIRED_SPEED_KEY, v);
        redis_client.getCommandIs(GRIPPER_DESIRED_FORCE_KEY, f);
        if (m == "m" || m == "g" || m == "o") gripper_mode = m;
        if (w >= 0.0 && w <= gripper_max_width) gripper_desired_width = w;
        // A move the fingers aren't at (it was never finished, or something else
        // moved them since) isn't the hand's state: its current width is. Keeping
        // the stale target would make a client's first "open" look already sent.
        // (A grasp stays a grasp: the fingers stop on what they hold.)
        if (gripper_mode != "g" && std::abs(gripper_desired_width - gripper_state.width) > 0.002) {
          gripper_mode = "m";
          gripper_desired_width = gripper_state.width;
        }
        if (v > 0.0) gripper_desired_speed = v;
        if (f > 0.0) gripper_desired_force = f;
      } catch (const std::exception& ex) {
        std::cout << "no last command in Redis (" << ex.what() << "): holding the current width" << std::endl;
        gripper_mode = "m";
      }
      grasp_success = gripper_state.is_grasped ? "1" : "0";
      std::cout << "not homed (max width " << gripper_max_width << "): fingers left at " << gripper_state.width
                << " m, grasped " << gripper_state.is_grasped << ", last command " << gripper_mode << " "
                << gripper_desired_width << std::endl;
    }
    gripper_desired_width_tmp = gripper_desired_width;
    gripper_desired_speed_tmp = gripper_desired_speed;
    gripper_desired_force_tmp = gripper_desired_force;
    gripper_mode_tmp = gripper_mode;

    redis_client.setCommandIs(GRIPPER_MODE_KEY, gripper_mode);
    redis_client.setCommandIs(GRIPPER_DESIRED_WIDTH_KEY, std::to_string(gripper_desired_width));
    redis_client.setCommandIs(GRIPPER_DESIRED_SPEED_KEY, std::to_string(gripper_desired_speed));
    redis_client.setCommandIs(GRIPPER_DESIRED_FORCE_KEY, std::to_string(gripper_desired_force));
    redis_client.setCommandIs(GRIPPER_GRASP_SUCCESS_KEY, grasp_success);
    // nothing running; the last result as the hand stands (homed and opened: reached; holding: held)
    redis_client.setCommandIs(GRIPPER_RESULT_KEY, homed ? "reached" : (gripper_state.is_grasped ? "held" : ""));
    redis_client.setCommandIs(GRIPPER_BUSY_KEY, "0");

    // Homing + init done and the command keys are at their defaults; from here
    // client commands are honored. Flip the ready flag so waiting clients
    // proceed.
    redis_client.setCommandIs(GRIPPER_READY_KEY, "1");

    int failed_flag = 0;

    {
      std::unique_lock<std::shared_mutex> lock(redis_exchange_mutex);
      redis_exchange_data.current_width = gripper_state.width;
      redis_exchange_data.max_width = gripper_max_width;
      redis_exchange_data.desired_width = gripper_desired_width;
      redis_exchange_data.desired_speed = gripper_desired_speed;
      redis_exchange_data.desired_force = gripper_desired_force;
      redis_exchange_data.mode = gripper_mode;
      redis_exchange_data.grasp_success = grasp_success;
      redis_exchange_data.has_state = true;
    }

    redis_thread_running.store(true, std::memory_order_relaxed);
    redis_thread = std::thread(redis_transfer);

    runloop = 1;
    while(runloop)
    {
      gripper_state = gripper.readOnce();

      if(redis_thread_failed.load(std::memory_order_relaxed)) {
        throw std::runtime_error("Gripper Redis transfer thread failed");
      }

      {
        std::unique_lock<std::shared_mutex> lock(redis_exchange_mutex, std::try_to_lock);
        if(lock.owns_lock()) {
          redis_exchange_data.current_width = gripper_state.width;
          redis_exchange_data.max_width = gripper_max_width;
          redis_exchange_data.has_state = true;
          gripper_desired_width_tmp = redis_exchange_data.desired_width;
          gripper_desired_speed_tmp = redis_exchange_data.desired_speed;
          gripper_desired_force_tmp = redis_exchange_data.desired_force;
          gripper_mode_tmp = redis_exchange_data.mode;
        }
      }

      if(gripper_desired_width != gripper_desired_width_tmp ||
         gripper_desired_speed != gripper_desired_speed_tmp ||
         gripper_desired_force != gripper_desired_force_tmp ||
         gripper_mode != gripper_mode_tmp)
      {
        flag_command_changed = true;
        gripper_desired_width = gripper_desired_width_tmp;
        gripper_desired_speed = gripper_desired_speed_tmp;
        gripper_desired_force = gripper_desired_force_tmp;
        gripper_mode = gripper_mode_tmp;
      }

      if(flag_command_changed || failed_flag)
      // if(flag_command_changed)
      {
       std::string result = "";
       setStatus("1", "");
       try {
        // gripper.stop();
        if(gripper_mode == "m" || gripper_mode == "o")
        {
          // Move the fingers to the target width and HOLD there. No retry /
          // back-off: libfranka reports move() as "failed" when the fingers
          // stop early (e.g. closing onto an object before reaching the
          // target width), but we want to keep holding that width — the old
          // behavior re-opened to current+1 cm and kept backing off every
          // loop, which released a held object on the lift.
          // A restarted unhomed hand reports max_width=0. Its configured opening
          // target is still available; the current gap always comes from readOnce().
          const double target = gripper_mode == "o" ? gripper_max_width : gripper_desired_width;
          const bool moved = gripper.move(target, gripper_desired_speed);
          failed_flag = 0;
          franka::GripperState after = gripper.readOnce();
          {
            std::unique_lock<std::shared_mutex> lock(redis_exchange_mutex);
            redis_exchange_data.current_width = after.width;
          }
          result = moved && std::abs(after.width - target) <= GRIPPER_REACHED_TOL ? "reached" : "stopped_short";
        }
        else if(gripper_mode == "g")
        {
          // Mark the grasp as in flight so the Python side can tell a fresh
          // result from a stale one (grasp() below blocks until done).
          {
            std::unique_lock<std::shared_mutex> lock(redis_exchange_mutex);
            redis_exchange_data.grasp_success = GRIPPER_GRASP_PENDING;
          }
          // try {
          bool grasp_successful = gripper.grasp(0.0, gripper_desired_speed, gripper_desired_force, 1.0, 1.0);
            // begin_move_flag.store(1);
            // bool grasp_successful = gripper.grasp(gripper_desired_width, gripper_desired_speed, gripper_desired_force, 1.0, 1.0);
            // bool grasp_successful = gripper.grasp(0, gripper_desired_speed, gripper_desired_force, 0, 0);
          // Re-read the finger width after the blocking grasp. libfranka's
          // grasp() returns true even on an empty full-close given the wide
          // epsilon window above, so an object is only "held" if grasp()
          // succeeded AND the fingers ended up apart by more than
          // GRIPPER_GRASP_MIN_WIDTH.
          franka::GripperState post_grasp_state = gripper.readOnce();
          bool object_held =
              grasp_successful && (post_grasp_state.width > GRIPPER_GRASP_MIN_WIDTH);
          {
            std::unique_lock<std::shared_mutex> lock(redis_exchange_mutex);
            redis_exchange_data.current_width = post_grasp_state.width;
            redis_exchange_data.grasp_success = object_held ? "1" : "0";
            redis_exchange_data.has_state = true;
          }
          result = object_held ? "held" : "empty";
          std::cout << "grasp status: " << grasp_successful
                    << " width: " << post_grasp_state.width
                    << " held: " << object_held << "\n";
          if (!grasp_successful) {
            failed_flag = 1;            
          } else {
            failed_flag = 0;
          }
          // } catch(...) {
            // std::cout << "catch\n";
            // failed_flag = 1;  
            // if (!grasp_successful) {
            //   gripper_desired_width = gripper_state.width + 0.01;
            //   failed_flag = 1;
            //   gripper.grasp(0.0, gripper_desired_speed, gripper_desired_force, 1.0, 1.0);
            // } else {
            //   begin_move_flag.store(0);
            //   failed_flag = 0;
            // }
          // }
          // std::cout << "grasp succesful : " << grasp_successful << "  force : " << gripper_desired_force << std::endl;
          // std::lock_guard<std::mutex> lock(mtx);
          // flag_blocking_call_executed = true;                    
        }
        else if (gripper_mode == "h" || gripper_mode == "home") {
          // Re-home (launch.sh's i key): the hand's open-close that measures its widest. A hand homed while something
          // blocked its fingers takes that width as its widest, and every open is cut to it (2026-11-18: 6.03 cm).
          // Empty the hand first. Then open to the new widest.
          std::cout << "homing the gripper (asked; max width was " << gripper_max_width << ")" << std::endl;
          {
            std::unique_lock<std::shared_mutex> lock(redis_exchange_mutex);
            redis_exchange_data.homed_update = 0;
          }
          if (!gripper.homing()) throw std::runtime_error("gripper homing failed");
          franka::GripperState after = gripper.readOnce();
          if (!(after.max_width > 0.0)) throw std::runtime_error("no measured width after homing");
          gripper_max_width = after.max_width;
          bool opened = gripper.move(gripper_max_width, 0.1);
          after = gripper.readOnce();
          {
            std::unique_lock<std::shared_mutex> lock(redis_exchange_mutex);
            redis_exchange_data.homed_update = 1;
            redis_exchange_data.max_width = gripper_max_width;
            redis_exchange_data.current_width = after.width;
            redis_exchange_data.grasp_success = "0";
          }
          std::cout << "homed: max width " << gripper_max_width << ", fingers at " << after.width << std::endl;
          result = opened && std::abs(after.width - gripper_max_width) <= GRIPPER_REACHED_TOL ? "reached" : "stopped_short";
          failed_flag = 0;
        }
        else
        {
          std::cout << "WARNING : gripper mode not regognized. Use g for grasp, m for move, h to re-home\n"<< std::endl;
        }
       } catch (const franka::CommandException& ex) {
        // The hand refused this command: say so and drop it (no retry); the
        // fingers stay as they are and the next command is tried as usual.
        failed_flag = 0;
        std::string e = std::to_string(std::chrono::duration<double>(
                            std::chrono::system_clock::now().time_since_epoch()).count()) +
                        " " + gripper_mode + " " + std::to_string(gripper_desired_width) + " " + ex.what();
        std::cout << "COMMAND REFUSED (dropped, driver keeps running): " << e << std::endl;
        result = "refused";
        try {
          franka::GripperState now = gripper.readOnce();
          std::unique_lock<std::shared_mutex> lock(redis_exchange_mutex);
          redis_exchange_data.current_width = now.width;
          if (gripper_mode == "g") redis_exchange_data.grasp_success = now.is_grasped ? "1" : "0";
          redis_exchange_data.error = e;
          redis_exchange_data.error_write_requested = true;
        } catch (const franka::CommandException&) {
          std::unique_lock<std::shared_mutex> lock(redis_exchange_mutex);
          redis_exchange_data.error = e;
          redis_exchange_data.error_write_requested = true;
        }
       }
        setStatus("0", result);
        flag_command_changed = false;
      }

      // std::cout << counter << "\n";

      // if(counter % 500 == 0)
      // {
        // std::cout << "counter : " << counter << std::endl;
      // }
      counter++;
    }

    stopRedisThread();
    if (release_on_exit) {
      std::cout << "stopping: releasing the hand" << std::endl;
      gripper.stop();
    } else {
      std::cout << "stopping: the hand left as it is (SIGTERM)" << std::endl;
    }


  } catch (const std::exception& ex) {
    // print exception
    stopRedisThread();
    std::cout << ex.what() << std::endl;
  }

  if (redis_thread_exception != nullptr) {
    try {
      std::rethrow_exception(redis_thread_exception);
    } catch (const std::exception& ex) {
      std::cout << "Gripper Redis transfer thread error: " << ex.what() << std::endl;
    }
  }



  redis_client.setCommandIs(GRIPPER_READY_KEY, "0");
  return 0;
}
