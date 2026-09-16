cmake_minimum_required(VERSION 3.0.2)
project(common_navigation)

find_package(catkin REQUIRED COMPONENTS
  rospy
  sensor_msgs
  geometry_msgs
  nav_msgs
  tf
  cv_bridge
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/common_controller.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)
