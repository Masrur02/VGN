cmake_minimum_required(VERSION 3.8)
project(go2_video_publisher)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_INCLUDE_DIRECTORIES_BEFORE ON)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
find_package(Threads REQUIRED)

set(UNITREE_SDK_DIR "/home/unitree/Youwei/unitree_sdk2" CACHE PATH "Path to the unitree_sdk2 source tree")
set(UNITREE_SDK_LIB_DIR "${UNITREE_SDK_DIR}/lib/${CMAKE_SYSTEM_PROCESSOR}")
set(UNITREE_DDS_LIB_DIR "${UNITREE_SDK_DIR}/thirdparty/lib/${CMAKE_SYSTEM_PROCESSOR}")
set(UNITREE_INCLUDE_DIR "${UNITREE_SDK_DIR}/include")
set(UNITREE_THIRDPARTY_INCLUDE_DIR "${UNITREE_SDK_DIR}/thirdparty/include")

if(NOT EXISTS "${UNITREE_INCLUDE_DIR}")
  message(FATAL_ERROR "unitree_sdk2 headers not found under ${UNITREE_INCLUDE_DIR}")
endif()

if(NOT EXISTS "${UNITREE_SDK_LIB_DIR}/libunitree_sdk2.a")
  message(FATAL_ERROR "unitree_sdk2 static library not found under ${UNITREE_SDK_LIB_DIR}")
endif()

if(NOT EXISTS "${UNITREE_DDS_LIB_DIR}/libddsc.so")
  message(FATAL_ERROR "Unitree DDS runtime library not found under ${UNITREE_DDS_LIB_DIR}")
endif()

include_directories(BEFORE
  "${UNITREE_INCLUDE_DIR}"
  "${UNITREE_THIRDPARTY_INCLUDE_DIR}"
  "${UNITREE_THIRDPARTY_INCLUDE_DIR}/ddscxx")

add_library(unitree_sdk2 STATIC IMPORTED GLOBAL)
set_target_properties(unitree_sdk2 PROPERTIES
  IMPORTED_LOCATION "${UNITREE_SDK_LIB_DIR}/libunitree_sdk2.a")
target_include_directories(unitree_sdk2 INTERFACE "${UNITREE_INCLUDE_DIR}")

add_library(ddsc SHARED IMPORTED GLOBAL)
set_target_properties(ddsc PROPERTIES
  IMPORTED_LOCATION "${UNITREE_DDS_LIB_DIR}/libddsc.so"
  IMPORTED_NO_SONAME TRUE)
target_include_directories(ddsc INTERFACE "${UNITREE_THIRDPARTY_INCLUDE_DIR}")
target_link_libraries(ddsc INTERFACE Threads::Threads)

add_library(ddscxx SHARED IMPORTED GLOBAL)
set_target_properties(ddscxx PROPERTIES
  IMPORTED_LOCATION "${UNITREE_DDS_LIB_DIR}/libddscxx.so"
  IMPORTED_NO_SONAME TRUE)
target_include_directories(ddscxx INTERFACE
  "${UNITREE_THIRDPARTY_INCLUDE_DIR}"
  "${UNITREE_THIRDPARTY_INCLUDE_DIR}/ddscxx")
target_link_libraries(ddscxx INTERFACE Threads::Threads)

add_executable(go2_video_publisher_node
  src/go2_video_publisher_node.cpp)

ament_target_dependencies(go2_video_publisher_node
  rclcpp
  sensor_msgs)

target_link_libraries(go2_video_publisher_node
  ${OpenCV_LIBS})

add_executable(go2_cmd_vel_node
  src/go2_cmd_vel_node.cpp)

ament_target_dependencies(go2_cmd_vel_node
  geometry_msgs
  rclcpp)

add_executable(go2_cmd_vel_helper
  src/go2_cmd_vel_helper.cpp)

target_include_directories(go2_cmd_vel_helper BEFORE PRIVATE
  "${UNITREE_INCLUDE_DIR}"
  "${UNITREE_THIRDPARTY_INCLUDE_DIR}"
  "${UNITREE_THIRDPARTY_INCLUDE_DIR}/ddscxx")

target_link_libraries(go2_cmd_vel_helper
  unitree_sdk2
  ddsc
  ddscxx
  Threads::Threads)

target_link_options(go2_cmd_vel_helper PRIVATE
  "-Wl,--disable-new-dtags")

set_target_properties(go2_cmd_vel_helper PROPERTIES
  BUILD_RPATH "${UNITREE_DDS_LIB_DIR}"
  INSTALL_RPATH "${UNITREE_DDS_LIB_DIR}")

add_executable(go2_video_grabber
  src/go2_video_grabber.cpp)

target_include_directories(go2_video_grabber BEFORE PRIVATE
  "${UNITREE_INCLUDE_DIR}"
  "${UNITREE_THIRDPARTY_INCLUDE_DIR}"
  "${UNITREE_THIRDPARTY_INCLUDE_DIR}/ddscxx")

target_link_libraries(go2_video_grabber
  unitree_sdk2
  ddsc
  ddscxx
  Threads::Threads)

target_link_options(go2_video_grabber PRIVATE
  "-Wl,--disable-new-dtags")

set_target_properties(go2_video_grabber PROPERTIES
  BUILD_RPATH "${UNITREE_DDS_LIB_DIR}"
  INSTALL_RPATH "${UNITREE_DDS_LIB_DIR}")

install(TARGETS
  go2_cmd_vel_helper
  go2_cmd_vel_node
  go2_video_publisher_node
  go2_video_grabber
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME})

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME})

ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/env-hooks/go2_video_publisher.sh.in")

ament_package()
