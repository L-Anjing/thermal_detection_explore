cmake_minimum_required(VERSION 3.16)
project(thermalnav_demo)
find_package(ament_cmake REQUIRED)
# Workspace configuration package. Runtime nodes live in ros2_pkgs/.
install(DIRECTORY config DESTINATION share/${PROJECT_NAME}
  PATTERN "vlm_local.sh" EXCLUDE PATTERN "docker" EXCLUDE)
install(CODE "file(REMOVE_RECURSE \"${CMAKE_INSTALL_PREFIX}/share/${PROJECT_NAME}/config/fastlio\")")
install(CODE "file(REMOVE \"${CMAKE_INSTALL_PREFIX}/share/${PROJECT_NAME}/config/robot_diffdrive.yaml\" \"${CMAKE_INSTALL_PREFIX}/share/${PROJECT_NAME}/config/vlm_local.sh\")")
install(CODE "file(REMOVE_RECURSE \"${CMAKE_INSTALL_PREFIX}/share/${PROJECT_NAME}/config/docker\")")
ament_package()
