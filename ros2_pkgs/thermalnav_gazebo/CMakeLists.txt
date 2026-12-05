cmake_minimum_required(VERSION 3.8)
project(thermalnav_gazebo)
find_package(ament_cmake REQUIRED)
install(DIRECTORY launch config worlds DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE)
install(PROGRAMS scripts/scout_command.py DESTINATION lib/${PROJECT_NAME})
ament_package()

install(CODE "file(REMOVE \"${CMAKE_INSTALL_PREFIX}/lib/${PROJECT_NAME}/diffdrive_command.py\" \"${CMAKE_INSTALL_PREFIX}/share/${PROJECT_NAME}/launch/diffdrive.launch.py\" \"${CMAKE_INSTALL_PREFIX}/share/${PROJECT_NAME}/launch/diffdrive_model.py\" \"${CMAKE_INSTALL_PREFIX}/share/${PROJECT_NAME}/worlds/diffdrive_validation.world\")")

install(CODE "file(REMOVE \"${CMAKE_INSTALL_PREFIX}/share/${PROJECT_NAME}/worlds/indoor.sdf\")")
