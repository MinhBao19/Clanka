cmake_minimum_required(VERSION 2.8.3)

project(baxter_body_module_pkg)

find_package(catkin REQUIRED COMPONENTS
    rospy
    std_msgs
    geometry_msgs
    sensor_msgs
    tf
)

catkin_python_setup()

catkin_package(
    CATKIN_DEPENDS
        rospy
        std_msgs
        geometry_msgs
        sensor_msgs
        tf
)

include_directories(
    ${catkin_INCLUDE_DIRS}
)

catkin_install_python(
    PROGRAMS
        scripts/run_joint_controller.py
        scripts/run_robot_state_publisher.py
    DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(
    DIRECTORY
        config
        launch
    DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)