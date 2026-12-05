**# Baxter SSH, ROS, and Recovery Guide**

This document explains how to connect to Baxter, which environment commands should be run in, how to access ROS, and how to perform basic diagnostics.

**---**

**# 1. Understand the Different Environments**

There are several different environments involved when working with Baxter.

**## Layer 1: Ubuntu Host PC**

This is the laptop/workstation connected directly to Baxter by Ethernet.

Typical prompt:

```text

minhbao@minhbao-ROG-Zephyrus-G16-GU603VI-GU603VI:\~$

```

Use this environment for:

* configuring the Ethernet connection to Baxter;

* SSHing into Baxter;

* starting the Baxter Docker container;

* running the host-side thesis software and Python virtual environment.

**---**

**## Layer 2: Baxter as `ruser`**

Connect from the Ubuntu host using:

```bash

ssh ruser@192.168.0.10

```

Typical prompt:

```text

ruser@011403P0006 \~ $

```

Use this environment for:

* Baxter ROS commands;

* enabling/disabling Baxter;

* camera commands;

* checking ROS topics and nodes;

* Baxter SDK examples such as keyboard teleoperation.

Do not run host-side thesis Python programs here.

**---**

**## Layer 3: Baxter as `root`**

From the Baxter `ruser` shell:

```bash

su -

```

Typical prompt:

```text

011403P0006 \~ #

```

Use root only for:

* Baxter system configuration;

* `robot_config`;

* starting/stopping system services;

* password management;

* examining `/opt/hlr`;

* recovery and low-level diagnostics.

Normal ROS operation should generally be performed as `ruser`.

**---**

**## Layer 4: Baxter Docker Container on Ubuntu Host**

This container runs the ROS Kinetic side of the thesis project.

From the Ubuntu host:

```bash

docker exec -it baxter bash

```

Use this environment for:

* `baxter_body_module_pkg`;

* ROS nodes developed for the thesis;

* communicating between the modern Ubuntu host and Baxter's ROS master.

This is ****not the operating system running inside the physical Baxter robot****.

**---**

**# 2. Robot Network Information**

Baxter hostname:

```text

011403P0006

```

Baxter external IP:

```text

192.168.0.10

```

Ubuntu host IP:

```text

192.168.0.100

```

Ubuntu Ethernet interface:

```text

enp56s0

```

Network:

```text

192.168.0.0/24

```

**---**

**# 3. Connect the Ubuntu Host to Baxter**

****Run on: Ubuntu host****

Configure the Ethernet interface:

```bash

sudo ip addr flush dev enp56s0

sudo ip addr add 192.168.0.100/24 dev enp56s0

sudo ip link set enp56s0 up

```

Verify:

```bash

ip addr show enp56s0

```

Expected:

```text

inet 192.168.0.100/24

```

Test connectivity:

```bash

ping 192.168.0.10

```

Baxter should respond before continuing.

Stop the continuous ping with:

```text

Ctrl+C

```

**---**

**# 4. SSH into Baxter**

****Run on: Ubuntu host****

```bash

ssh ruser@192.168.0.10

```

Alternatively, if hostname resolution is configured:

```bash

ssh ruser@011403P0006

```

After connecting, the prompt should resemble:

```text

ruser@011403P0006 \~ $

```

Verify:

```bash

hostname

whoami

```

Expected:

```text

011403P0006

ruser

```

**---**

**# 5. Load Baxter's ROS Environment**

****Run on: Baxter as `ruser`****

Every new SSH terminal should source:

```bash

source /opt/ros/indigo/setup.bash

source /home/ruser/ros-ws/devel/setup.bash

```

The prompt may change to something similar to:

```text

[ros baxter (http\://011403P0006:11311)] ruser@011403P0006 \~ $

```

Check:

```bash

echo $ROS_DISTRO

echo $ROS_MASTER_URI

```

Expected:

```text

indigo

http\://011403P0006:11311

```

`http\://localhost:11311` may also refer to the same local ROS master when commands are being executed directly on Baxter, depending on how the environment was sourced.

Do ****not**** start another `roscore` if Baxter already has one running.

Verify the existing ROS master with:

```bash

rosnode list

```

**---**

**# 6. Basic Baxter Health Check**

****Run on: Baxter as `ruser`, ROS sourced****

Check important nodes:

```bash

rosnode list | sort

```

Important nodes normally include:

```text

/realtime_loop

/robot_state_publisher

/PositionKinematicsNode_left

/PositionKinematicsNode_right

/end_effector_publisher

/rcloader_left

/rcloader_right

```

Check the realtime controller:

```bash

rosnode list | grep realtime

```

Check the kinematics nodes:

```bash

rosnode list | grep PositionKinematics

```

Check robot state:

```bash

rostopic echo -n 1 /robot/state

```

Check joint feedback:

```bash

rostopic echo -n 1 /robot/joint_states

```

Check its publication rate:

```bash

rostopic hz /robot/joint_states

```

Stop with:

```text

Ctrl+C

```

**---**

**# 7. Enable and Disable Baxter**

Before enabling Baxter:

* ensure the workspace around both arms is clear;

* make sure nobody is touching the robot;

* know where the E-stop is;

* check `/robot/state` for errors.

****Run on: Baxter as `ruser`, ROS sourced****

Check current status:

```bash

rosrun baxter_tools enable_robot.py -s

```

Enable:

```bash

rosrun baxter_tools enable_robot.py -e

```

Disable:

```bash

rosrun baxter_tools enable_robot.py -d

```

If Baxter reports:

```text

Failed to enable robot

```

do not immediately attempt teleoperation.

Instead check:

```bash

rostopic echo -n 1 /robot/state

```

**---**

**# 8. Baxter Keyboard Teleoperation**

****Run on: Baxter as `ruser`, ROS sourced****

First enable Baxter:

```bash

rosrun baxter_tools enable_robot.py -e

```

Then start keyboard joint control:

```bash

rosrun baxter_examples joint_position_keyboard.py

```

Follow the key bindings displayed by the program.

Keep the E-stop accessible while testing.

**---**

**# 9. Tuck and Untuck the Arms**

****Run on: Baxter as `ruser`, ROS sourced****

Enable Baxter first:

```bash

rosrun baxter_tools enable_robot.py -e

```

Untuck:

```bash

rosrun baxter_tools tuck_arms.py -u

```

Tuck:

```bash

rosrun baxter_tools tuck_arms.py -t

```

Untucking is useful for placing Baxter into its normal operational arm configuration.

**---**

**# 10. Camera Commands**

****Run on: Baxter as `ruser`, ROS sourced****

List cameras:

```bash

rosservice call /cameras/list

```

Expected cameras:

```text

head_camera

left_hand_camera

right_hand_camera

```

Reset the camera subsystem:

```bash

rosservice call /cameras/reset

```

Open right-hand camera:

```bash

rosrun baxter_tools camera_control.py -o right_hand_camera

```

Open left-hand camera:

```bash

rosrun baxter_tools camera_control.py -o left_hand_camera

```

Open head camera:

```bash

rosrun baxter_tools camera_control.py -o head_camera

```

Check whether images are arriving:

```bash

rostopic hz /cameras/right_hand_camera/image

```

If another camera refuses to open, close/reset the currently active camera first. Previous testing confirmed that the cameras themselves work and that some earlier failures were caused by camera resource/port conflicts.

**---**

**# 11. Root Access on Baxter**

****Starting from: Baxter as `ruser`****

Become root:

```bash

su -

```

Enter the root password.

Expected prompt:

```text

011403P0006 \~ #

```

Root should be used only when system-level access is required.

**---**

**# 12. Load the Rethink System Environment**

****Run on: Baxter as `root`****

For Rethink low-level utilities:

```bash

source /opt/hlr/live/etc/setup.sh

```

The prompt may change to:

```text

[ros baxter (http\://011403P0006:11311)] 011403P0006 \~ #

```

This environment is different from the normal `ruser` ROS development workspace.

**---**

**# 13. Run `robot_config`**

`robot_config` performs low-level Baxter/JCB configuration checks.

Do ****not**** run the diagnostic while `MotorController` is controlling the JCBs.

**## Step 1: Disable Baxter**

****Run on: Baxter as `ruser`, ROS sourced****

```bash

rosrun baxter_tools enable_robot.py -d

```

**## Step 2: Become root**

```bash

su -

```

**## Step 3: Stop the Baxter runtime**

```bash

/etc/init.d/rethink stop

```

Verify that `MotorController` has stopped:

```bash

ps aux | grep MotorController | grep -v grep

```

There should be no output.

**## Step 4: Run diagnostic**

```bash

source /opt/hlr/live/etc/setup.sh

robot_config -d

```

A healthy result should include messages similar to:

```text

JCB firmware is OK.

Checking jcb datablock status... OK.

Morphology is OK.

JCB configuration is OK.

Robot data files are up to date.

```

Check the resulting status:

```bash

cat /opt/hlr/rethink-rsdk/log/robot_config.status

```

Healthy result:

```text

[OK]

```

**## Important: `JrcpInitFailed`**

If `robot_config -d` reports:

```text

Failed to put jcbs into boot mode.

eth-jfiload returned 2 (JrcpInitFailed)

Is the MotorController running?

```

first check whether `MotorController` is still running:

```bash

ps aux | grep MotorController | grep -v grep

```

Do not immediately assume that the JCB firmware is damaged.

**## Step 5: Restart Baxter runtime**

After diagnostics:

```bash

/etc/init.d/rethink start

```

Allow the runtime time to initialise before attempting to enable Baxter.

**---**

**# 14. Root and `hlr` Password Reset**

****Run on: Baxter as `root`****

Change root password:

```bash

passwd

```

Change `hlr` password:

```bash

passwd hlr

```

Verify the `hlr` account:

```bash

cat /etc/passwd | grep hlr

```

Known Baxter accounts can also be inspected with:

```bash

cat /etc/passwd | grep bash

```

**---**

**# 15. Baxter Internal Network Configuration**

****Run on: Baxter as `root`****

Inspect only:

```bash

cat /etc/conf.d/net

```

Known configuration includes:

```text

dhcpcd_defaults_net0="-b -t 0 --noipv4ll"

dhcpcd_static_address_net0="-S ip_address=192.168.0.10/24"

dhcpcd_gateway_net0="-S routers=0.0.0.0"

config_net0="

autoipd

dhcp

"

dhcpcd_net1="-b -t 0 --noipv4ll -S ip_address=203.0.113.1/24"

config_net1="dhcp"

```

Do not modify `net1` simply because its address looks unusual. It is part of Baxter's internal configuration and changing it can restart dependent Rethink services.

**---**

**# 16. Host-Side Thesis Code**

Return to the ****Ubuntu host**** for the modern perception/controller software.

Do not run `host_core` programs inside Baxter's Gentoo installation.

Typical environment:

```bash

cd \~/ros_stuff/Baxter-Reborn

source .venv/bin/activate

cd host_core

```

The prompt should show the Python virtual environment:

```text

(.venv)

```

Host-side Python modules should be run from here.

**---**

**# 17. Docker ROS Environment**

The Docker container is also running on the ****Ubuntu host****, not on Baxter.

Normally use the project startup script rather than configuring everything manually.

From the Ubuntu host:

```bash

cd \~/ros_stuff/Baxter-Reborn

./terminal_startup.sh real

```

The terminal launcher starts the ROS and host tabs and invokes `./startup_baxter.sh real` in the startup tab. Use `./terminal_startup.sh sim` for simulation. Both scripts require a mode argument.

**Workspace correction:** Run `baxter.sh` inside Docker, not on the Ubuntu host. The correct script is `/home/ros/Baxter-Reborn/ros_ws/baxter.sh`, not the old `/home/ros/ros_ws/baxter.sh` (which was found with a placeholder hostname). In real mode use `source ./baxter.sh 192.168.0.10` from the repository workspace. Ensure the launcher scripts have been corrected accordingly.

To manually enter an already running container:

```bash

docker exec -it baxter bash

```

Inside the container, verify:

```bash

echo $ROS_MASTER_URI

echo $ROS_IP

echo $ROS_HOSTNAME

```

For communication with the physical Baxter, expected networking is approximately:

```text

ROS_MASTER_URI=http\://192.168.0.10:11311

ROS_IP=192.168.0.100

ROS_HOSTNAME=192.168.0.100

```

The exact workspace setup inside the container depends on the current `Baxter-Reborn` build. Prefer the project's startup scripts rather than manually sourcing an old workspace path.

**---**

**# 18. Which Environment Should I Use?**

\| Task                       | Environment     |

\| -------------------------- | --------------- |

\| Configure Ethernet         | Ubuntu host     |

\| Ping Baxter                | Ubuntu host     |

\| SSH into Baxter            | Ubuntu host     |

\| Baxter ROS commands        | Baxter `ruser`  |

\| Enable/disable Baxter      | Baxter `ruser`  |

\| Keyboard teleoperation     | Baxter `ruser`  |

\| Camera control             | Baxter `ruser`  |

\| ROS topics/nodes on Baxter | Baxter `ruser`  |

\| `robot_config`             | Baxter `root`   |

\| Rethink services           | Baxter `root`   |

\| Password changes           | Baxter `root`   |

\| Host perception            | Ubuntu `.venv`  |

\| Host OCRA controller       | Ubuntu `.venv`  |

\| Thesis ROS body module     | Docker          |

\| Baxter hardware ROS master | Physical Baxter |

**---**

**# 19. Quick Start: Normal Baxter Session**

For a normal session, the full procedure is:

**## Ubuntu host**

```bash

sudo ip addr flush dev enp56s0

sudo ip addr add 192.168.0.100/24 dev enp56s0

sudo ip link set enp56s0 up

ping -c 3 192.168.0.10

ssh ruser@192.168.0.10

```

**## Baxter `ruser`**

```bash

source /opt/ros/indigo/setup.bash

source /home/ruser/ros-ws/devel/setup.bash

rosnode list | grep realtime

rostopic echo -n 1 /robot/state

rosrun baxter_tools enable_robot.py -s

```

If everything is healthy:

```bash

rosrun baxter_tools enable_robot.py -e

```

Baxter is then ready for an SDK example, teleoperation, or communication with the thesis software.

**---**

**# 20. Quick Start: Thesis Development**

The normal architecture is:

```text

Physical Baxter

192.168.0.10

ROS Indigo

        │

        │ Ethernet

        ▼

Ubuntu Host

192.168.0.100

        │

        ├── host_core

        │   └── Python .venv

        │

        └── Baxter Docker container

            └── ROS Kinetic / baxter_body_module_pkg

```

Therefore:

****Baxter SSH terminal****

Used for robot-side monitoring and Baxter SDK commands.

****Ubuntu `.venv` terminal****

Used for perception, OCRA retargeting, evaluation, and other `host_core` Python programs.

****Docker terminal****

Used for the ROS body module and robot-side bridge components developed as part of the thesis.

Do not interchange commands between these three terminals unless the program was specifically designed to run there.

**---**

**# 21. Useful Diagnostics**

**## Baxter ROS nodes**

```bash

rosnode list | sort

```

**## Baxter topics**

```bash

rostopic list | sort

```

**## Robot state**

```bash

rostopic echo -n 1 /robot/state

```

**## Joint states**

```bash

rostopic echo -n 1 /robot/joint_states

```

**## Realtime controller**

```bash

rosnode list | grep realtime

```

**## Kinematics**

```bash

rosnode list | grep PositionKinematics

```

**## Low-level processes**

```bash

ps aux | grep -E "MotorController|PositionKinematics|RosRobotStatePublisher" | grep -v grep

```

**## System errors**

```bash

tail -f /var/log/messages

```

Stop monitoring with:

```text

Ctrl+C

```

**## Robot configuration status**

As root:

```bash

cat /opt/hlr/rethink-rsdk/log/robot_config.status

```

**---**

**# 22. Physical-Robot TF Troubleshooting

The physical Baxter TF tree was verified with:

```bash
rosrun tf tf_echo torso left_lower_shoulder
rosrun tf tf_echo torso right_lower_shoulder
```

Both returned continuous transforms. If the thesis robot-state publisher reports `Lookup would require extrapolation into the past`, while `tf_echo` works, investigate its lookup timestamp rather than assuming the TF tree is disconnected. Using `rospy.Time(0)` to request the latest available transform was proposed but **has not yet been verified in the source or on the robot**. For evaluation, retain and inspect source/receive timestamps.

# 23. Thesis Experiment Recording

The intended per-run output is:

```text
host_core/data/experiments/<run_id>/
├── metadata.json
├── perception.jsonl
├── controller_input.jsonl
├── commands.jsonl
├── robot_state.jsonl
└── controller_config.yaml
```

These are four JSONL streams inside one experiment directory, not four output directories. Check that both limbs and all streams are present, and validate time alignment before treating a physical trial as evaluation data. The full physical-robot acquisition path has **not yet been confirmed end-to-end**.

For physical operation, set `runtime.simulation: false` in `ros_ws/src/baxter_body_module_pkg/config/body_module.yaml`. A host-side `maximum_measured_joint_step` of `0.5` rad was previously found to work, but it is not a hard physical safety guarantee. Use short, slow supervised tests with clear space and E-stop access.

# 24. Known Working State**

The following were reported working during recovery and testing; they do not imply the full thesis recording pipeline is validated on hardware:

* Ethernet connection between Ubuntu host and Baxter

* SSH access as `ruser`

* root access

* Baxter ROS master

* `MotorController` / `/realtime_loop`

* left and right `PositionKinematicsNode`

* joint-state publication

* robot enable/disable

* Baxter SDK tools

* camera subsystem

* head, left-hand, and right-hand cameras

* Baxter URDF

* JCB firmware/configuration diagnostic

* Rethink SDK environment

The previous GUI/splash-screen investigation is historical and should not be treated as part of the normal SSH or ROS startup procedure.