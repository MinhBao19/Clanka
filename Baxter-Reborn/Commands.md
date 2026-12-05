# Baxter-Reborn Commands
This document contains the normal commands for running and testing the Baxter-Reborn system.

**---**

# 1. System Overview
The system is split between the Ubuntu host and the Baxter ROS Docker container.

```text

Human

  │

  ▼

Perception

  │

  │ Human pose UDP

  ▼

Host Controller

  │

  │ Joint command UDP :5007

  ▼

Baxter Body Module

  │

  ├── JointCommandReceiver

  ├── JointCommandController

  ├── BaxterArm

  ├── SafetyMonitor

  └── RobotStatePublisher

          │

          ├── UDP :5010 → Controller

          └── UDP :5011 → Offline evaluation

```

The host runs:

```text

Perception

Controller

Offline evaluation

```

Docker runs:

```text

ROS Kinetic

Baxter SDK

Gazebo

baxter_body_module_pkg

```

**---**

# 2. Main Startup Commands
Run these commands from the Ubuntu host.

## Simulation
```bash

cd ~/ros_stuff/Baxter-Reborn

./terminal_startup.sh sim

```

## Physical Baxter
```bash

cd ~/ros_stuff/Baxter-Reborn

./terminal_startup.sh real

```

The startup scripts handle the Docker environment and open the required ROS and host terminals.

**---**

# 3. Terminal Layout
The startup script opens:

```text

ROS 1 - Startup

ROS 2

ROS 3

ROS 4

Host 1

Host 2

Host 3

Host 4

```

The ROS terminals run inside Docker.

The Host terminals run directly on Ubuntu with the Python virtual environment activated.

**---**

# 4. Docker ROS Environment
Every ROS terminal should already have the Baxter environment configured by the startup script.

For simulation, this is equivalent to:

```bash

cd ~/ros_ws

source ./baxter.sh sim

source ~/Baxter-Reborn/ros_ws/devel/setup.bash

cd ~/Baxter-Reborn/ros_ws

```

For the physical robot:

```bash

cd ~/ros_ws

source ./baxter.sh

source ~/Baxter-Reborn/ros_ws/devel/setup.bash

cd ~/Baxter-Reborn/ros_ws

```

You should therefore ****not need to run these commands manually**** during normal operation.

**---**

# 5. Build the ROS Workspace
Only rebuild when the ROS-side source code has changed.

Run inside a Docker ROS terminal:

```bash

cd ~/Baxter-Reborn/ros_ws

catkin_make

source devel/setup.bash

```

Check that ROS can find the package:

```bash

rospack find baxter_body_module_pkg

```

**---**

# 6. Body Module Configuration
The robot-side configuration is:

```text

~/Baxter-Reborn/ros_ws/src/baxter_body_module_pkg/config/body_module.yaml

```

## Simulation
Set:

```yaml

runtime:

  controlled_limbs:
    - "left"
    - "right"

  simulation: true

```

## Physical Baxter
Set:

```yaml

runtime:

  controlled_limbs:
    - "left"
    - "right"

  simulation: false

```

The current body module supports both limbs. To test one limb, adjust `controlled_limbs` explicitly in the YAML.

The body module is always started with:

```bash

roslaunch baxter_body_module_pkg body_module.launch

```

**---**

# 7. Simulation Test
Start everything with:

```bash

cd ~/ros_stuff/Baxter-Reborn

./terminal_startup.sh sim

```

Then use the opened terminals as follows.

## ROS 1 - Startup
```bash

export __GL_SYNC_TO_VBLANK=0

roslaunch baxter_gazebo baxter_world.launch

```

**---**

## ROS 2 - Gazebo
```bash

cd ~/Baxter-Reborn/ros_ws

source /opt/ros/kinetic/setup.bash

source devel/setup.bash

rosrun baxter_tools enable_robot.py -e

rosrun baxter_tools enable_robot.py -s

roslaunch baxter_body_module_pkg body_module.launch

```

**---**

## ROS 3 - Enable Robot
**---**

## ROS 4 - Body Module
This starts:

```text

/baxter_joint_command_controller

/baxter_robot_state_publisher

```

**---**

## Host 1 - Perception
```bash
python -m perception.run_perception config/perception.yaml

```

**---**

## Host 2 - Controller
```bash

python -u -m controller.run_controller --config config/controller.yaml 

```

**---**

## Host 3 - Monitoring / Debugging
Use this terminal for temporary tests, logs, and UDP/network diagnostics. Do not start a second controller here.

**---**

## Host 4 - Offline evaluation
Run the offline evaluator here **after** completing a recording. No live evaluator is required.

```bash

ls -lt data/experiments/

python -m evaluation.run_evaluation --experiment data/experiments/<run_id> --config config/evaluation.yaml

```

Replace `<run_id>` with the recorded experiment directory name.

**---**

# 8. Simulation Startup Order
Recommended order:

```text

1\. ./terminal_startup.sh sim

2\. ROS 2

   roslaunch baxter_gazebo baxter_world.launch

3\. ROS 3

   rosrun baxter_tools enable_robot.py -e

4\. ROS 4

   roslaunch baxter_body_module_pkg body_module.launch

5\. Host 3

   Reserve for monitoring and debugging

6\. Host 2

   
python -u -m controller.run_controller --config config/controller.yaml 

7\. Host 1

   python -m perception.run_perception config/perception.yaml

```

The experiment recorder runs with the controller. Evaluate the recorded streams offline after the trial; no separate live evaluation process is required.

**---**

# 9. Quick Simulation Commands
```bash

# Ubuntu host

cd ~/ros_stuff/Baxter-Reborn

./terminal_startup.sh sim

```

Then:

```bash

# ROS 2

roslaunch baxter_gazebo baxter_world.launch

```

```bash

# ROS 3

rosrun baxter_tools enable_robot.py -e

```

```bash

# ROS 4

roslaunch baxter_body_module_pkg body_module.launch

```

```bash

# Host 1

<<<<<<< Updated upstream
<<<<<<< Updated upstream
python -m perception.run_perception config/perception.yaml
=======
=======
>>>>>>> Stashed changes
python -m perception.run_perception config/perception.yaml # check --help for current configuration/UDP options

>>>>>>> Stashed changes
```

```bash

# Host 2

python -u -m controller.run_controller --config config/controller.yaml 


```

```bash

# Host 3

# Monitoring and debugging (no second controller)

# Host 4 (after the trial)

python -m evaluation.run_evaluation --experiment data/experiments/<run_id> --config config/evaluation.yaml

```

**---**

# 10. Physical Baxter Preparation
Before starting the real-robot environment, connect the host to Baxter using Ethernet.

Run on the Ubuntu host:

```bash

sudo ip addr flush dev enp56s0

sudo ip addr add 192.168.0.100/24 dev enp56s0

sudo ip link set enp56s0 up

```

Check the connection:

```bash

ping -c 3 192.168.0.10

```

Baxter should respond before continuing.

**---**

# 11. Physical Baxter Test
Make sure `body_module.yaml` contains:

```yaml

runtime:

  controlled_limbs:
    - "left"
    - "right"

  simulation: false

```

Then start:

```bash

cd ~/ros_stuff/Baxter-Reborn

./terminal_startup.sh real

```

**---**

## ROS 1 - Startup
Leave this terminal running.

Check that the Docker ROS environment is connected to Baxter:

```bash

echo $ROS_MASTER_URI

```

Expected:

```text

http\://192.168.0.10:11311

```

Check that Baxter topics are visible:

```bash

rostopic list

```

**---**

## ROS 2 - Robot State / Monitoring
Check Baxter:

```bash

rostopic echo -n 1 /robot/state

```

You can also inspect joint states:

```bash

rostopic echo -n 1 /robot/joint_states

```

**---**

## ROS 3 - Enable Robot
Check the current state first:

```bash

rosrun baxter_tools enable_robot.py -s

```

Enable Baxter:

```bash

rosrun baxter_tools enable_robot.py -e

```

Verify:

```bash

rosrun baxter_tools enable_robot.py -s

```

To disable Baxter:

```bash

rosrun baxter_tools enable_robot.py -d

```

Keep the E-stop accessible during physical testing.

**---**

## ROS 4 - Body Module
```bash

roslaunch baxter_body_module_pkg body_module.launch

```

**---**

## Host 1 - Perception
```bash

python -m perception.run_perception  # check --help for current configuration/UDP options

```

**---**

## Host 2 - Controller
```bash

python -u -m controller.run_controller --config config/controller.yaml 

```

**---**

## Host 3 - Monitoring / Debugging
Use this terminal for temporary tests, logs, and UDP/network diagnostics. Do not start a second controller here.

**---**

## Host 4 - Offline evaluation
Keep this terminal available for diagnostics.

**---**

# 12. Physical Baxter Startup Order
Recommended order:

```text

1\. Configure Ethernet

2\. Check:

   ping 192.168.0.10

3\. ./terminal_startup.sh real

4\. ROS 2

   Check /robot/state

5\. ROS 3

   Check robot enable state

   Enable Baxter

6\. ROS 4

   Start body module

7\. Host 3

   Reserve for recording inspection and offline evaluation

8\. Host 2

   Start controller

9\. Host 1

   Start perception

```

**---**

# 13. Quick Physical Baxter Commands
On the Ubuntu host:

```bash

sudo ip addr flush dev enp56s0

sudo ip addr add 192.168.0.100/24 dev enp56s0

sudo ip link set enp56s0 up

ping -c 3 192.168.0.10

cd ~/ros_stuff/Baxter-Reborn

./terminal_startup.sh real

```

Then:

```bash

# ROS 2

rostopic echo -n 1 /robot/state

```

```bash

# ROS 3

rosrun baxter_tools enable_robot.py -s

rosrun baxter_tools enable_robot.py -e

```

```bash

# ROS 4

roslaunch baxter_body_module_pkg body_module.launch

```

```bash

# Host 1

python -m perception.run_perception  # check --help for current configuration/UDP options

```

```bash

# Host 2

python -u -m controller.run_controller --config config/controller.yaml 


```

```bash

# Host 3

# Monitoring and debugging (no second controller)

# Host 4 (after the trial)

python -m evaluation.run_evaluation --experiment data/experiments/<run_id> --config config/evaluation.yaml

```

**---**

# 14. Verify Baxter SDK Connection
Run inside a Docker ROS terminal:

```bash

python - <<'PY'

import baxter_interface

limb = baxter_interface.Limb("left")

print("Joint angles:")

print(limb.joint_angles())

print("Endpoint pose:")

print(limb.endpoint_pose())

PY

```

This should work in both simulation and real mode.

If it fails, fix the ROS/Baxter connection before running the body module.

**---**

# 15. TF Frames
The current Baxter TF frames used by the body module are based on:

```text

torso

left_lower_shoulder

left_lower_elbow

left_wrist

left_gripper_base

```

For the right arm:

```text

torso

right_lower_shoulder

right_lower_elbow

right_wrist

right_gripper_base

```

Check the left arm with:

```bash

rosrun tf tf_echo torso left_lower_shoulder

```

```bash

rosrun tf tf_echo torso left_lower_elbow

```

```bash

rosrun tf tf_echo torso left_wrist

```

```bash

rosrun tf tf_echo torso left_gripper_base

```

**---**

# 16. Body Module Checks
Check the loaded configuration:

```bash

rosparam get /baxter_body_module

```

Check the selected limb:

```bash

rosparam get /baxter_body_module/runtime/controlled_limbs

```

Check running nodes:

```bash

rosnode list | grep baxter

```

Expected custom nodes:

```text

/baxter_joint_command_controller

/baxter_robot_state_publisher

```

**---**

# 17. Test Without Robot Motion
For communication testing without allowing arm motion, set:

```yaml

control:

  enabled: false

```

Then start:

```bash

roslaunch baxter_body_module_pkg body_module.launch

```

The body module can receive commands and publish robot state without commanding Baxter.

After verifying communication, restore:

```yaml

control:

  enabled: true

```

**---**

# 18. First Physical Motion Test
For the first real movement test, use conservative settings:

```yaml

control:

  enabled: true

  position_speed: 0.10

  maximum_joint_step_rad:

    s0: 0.02

    s1: 0.02

    e0: 0.02

    e1: 0.02

    w0: 0.02

    w1: 0.02

    w2: 0.02

```

First obtain the current joint state:

```bash

python - <<'PY'

import baxter_interface

limb = baxter_interface.Limb("left")

print(limb.joint_angles())

PY

```

The first test command should use the robot's current measured joint values.

This verifies the command path without intentionally causing movement.

After that, make only a very small change to one joint.

For example:

```text

left_s0 = current_left_s0 + 0.02

```

Keep the E-stop accessible.

**---**

# 19. Network Ports
\| Data | Sender | Receiver | Port |

\|---|---|---|---:|

\| Human pose | Perception | Controller | Pose port |

\| Joint command | Controller | Body module | `5007` |

\| Robot state | Body module | Controller | `5010` |

\| Robot state | Body module | Evaluation | `5011` |

Relevant configuration:

```text

host_core/config/controller_network.yaml

host_core/config/evaluation.yaml

ros_ws/src/baxter_body_module_pkg/config/body_module.yaml

```

**---**

# 20. Normal Host Commands
The host terminals created by `terminal_startup.sh` already:

```text

activate .venv

cd ~/ros_stuff/Baxter-Reborn/host_core

```

Therefore the normal commands are simply:

## Perception
```bash

python -m perception.run_perception  # check --help for current configuration/UDP options

```

## Controller
```bash

python -u -m controller.run_controller --config config/controller.yaml 


```

## Offline evaluation (Host 4, after recording)
```bash

python -m evaluation.run_evaluation --experiment data/experiments/<run_id> --config config/evaluation.yaml

```

**---**

# 21. Normal ROS Commands
The ROS terminals created by `terminal_startup.sh` already:

```text

source Baxter SDK

source Baxter-Reborn ROS workspace

cd ~/Baxter-Reborn/ros_ws

```

Therefore the normal commands are simply:

## Gazebo
```bash

roslaunch baxter_gazebo baxter_world.launch

```

## Enable Baxter
```bash

rosrun baxter_tools enable_robot.py -e

```

## Disable Baxter
```bash

rosrun baxter_tools enable_robot.py -d

```

## Baxter Status
```bash

rosrun baxter_tools enable_robot.py -s

```

## Body Module
```bash

roslaunch baxter_body_module_pkg body_module.launch

```

**---**

# 22. What Not to Run
The following commands belong to the old architecture and should not be used.

Do not use the deleted launch files:

```text

joint_command_receiver.launch

baxter_robot_state_publisher.launch

```

Use:

```bash

roslaunch baxter_body_module_pkg body_module.launch

```

Check controller CLI arguments against the installed version; the current known command uses:

```text

--ocra-config

--network-config

```

Use:

```bash

python -u -m controller.run_controller --config config/controller.yaml 


```

Do not start a live evaluator as part of normal recording. Older documentation may contain:

```text

--evaluation-config

--ocra-config

```

Use:

```bash

# Offline evaluation: run after recording; no live evaluator required

```

Do not run Gazebo during a physical Baxter test.

Do not run:

```bash

./baxter.sh sim

```

during a physical Baxter test.

The startup script selects the correct Baxter environment.

**---**

# 23. Quick Reference
## Simulation
```text

Ubuntu:

    ./terminal_startup.sh sim

ROS 2:

    roslaunch baxter_gazebo baxter_world.launch

ROS 3:

    rosrun baxter_tools enable_robot.py -e

ROS 4:

    roslaunch baxter_body_module_pkg body_module.launch

Host 1:

    python -m perception.run_perception  # check --help for current configuration/UDP options

Host 2:

    python -u -m controller.run_controller --config config/controller.yaml 

Host 3:

    Monitoring / debugging

Host 4 (after recording):

    python -m evaluation.run_evaluation --experiment data/experiments/<run_id> --config config/evaluation.yaml

```

## Physical Baxter
```text

Ubuntu:

    Configure Ethernet

    ./terminal_startup.sh real

ROS 2:

    rostopic echo -n 1 /robot/state

ROS 3:

    rosrun baxter_tools enable_robot.py -s

    rosrun baxter_tools enable_robot.py -e

ROS 4:

    roslaunch baxter_body_module_pkg body_module.launch

Host 1:

    python -m perception.run_perception config/perception.yaml

Host 2:

    python -m controller.run_controller --config config/controller.yaml

Host 3:

    Monitoring / debugging

Host 4 (after recording):

    python -m evaluation.run_evaluation --experiment data/experiments/<run_id> --config config/evaluation.yaml

```

**---**

# 24. Architecture
## Simulation
```text

Ubuntu Host

│

├── Perception

├── Controller

├── Offline evaluation

│

└── Docker

    ├── ROS Kinetic

    ├── Baxter SDK

    ├── Gazebo Baxter

    └── baxter_body_module_pkg

```

## Physical Baxter
```text

Physical Baxter

192.168.0.10

       │

       │ Ethernet

       ▼

Ubuntu Host

192.168.0.100

       │

       ├── Perception

       ├── Controller

       ├── Offline evaluation

       │

       └── Docker

           ├── ROS Kinetic

           ├── Baxter SDK

           └── baxter_body_module_pkg

```

The host-side software remains the same between simulation and physical testing.

The main differences are:

```text

Simulation:

    ./terminal_startup.sh sim

    Gazebo provides Baxter

Physical:

    ./terminal_startup.sh real

    Physical Baxter provides the robot and ROS master

```

---

# Current recording and physical-robot notes (October 2026)

Experiments are intended to be recorded under `host_core/data/experiments/<run_id>/`, with `metadata.json`, `controller_config.yaml`, and four independent JSONL streams: `perception.jsonl`, `controller_input.jsonl`, `commands.jsonl`, and `robot_state.jsonl`. The generic offline evaluator should consume these recordings later. Check that all files are populated before relying on a trial.

**Physical TF:** Both `torso → left_lower_shoulder` and `torso → right_lower_shoulder` were verified using `rosrun tf tf_echo`. If the robot-state publisher reports TF extrapolation errors, check the lookup timestamp. Using the latest available transform (`rospy.Time(0)`) was proposed but not yet confirmed in the publisher. Do not treat robot-state recording as validated until these errors are resolved.

**Controller tuning:** A host measured-state step of `0.5` rad was reported to work in simulation; `0.05` and `1.5` caused problems. This is not a guaranteed physical safety limit. For hardware, start with slow, supervised motion and an accessible emergency stop.

**Docker startup:** `startup_baxter.sh` and `terminal_startup.sh` previously referred to the obsolete `/home/ros/ros_ws/baxter.sh`, whose hostname remained `baxter_hostname.local`. Use `/home/ros/Baxter-Reborn/ros_ws/baxter.sh` instead and verify your local startup scripts have been corrected.
