cmake_minimum_required(VERSION 3.0.2)
project(vgn_evaluation)

find_package(catkin REQUIRED COMPONENTS
  rospy
  geometry_msgs
  nav_msgs
  gazebo_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/eval_run.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)
