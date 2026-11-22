#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/humble/setup.bash
# Explicit roots avoid colcon stopping at the outer configuration package.
# Native DiffDrive needs no RL controller, LibTorch or Go2 interface packages.
exec colcon --log-base "$ROOT/log" build \
  --base-paths "$ROOT" "$ROOT/ros2_pkgs/thermalnav_active" "$ROOT/ros2_pkgs/thermalnav_gazebo" "$ROOT/ros2_pkgs/third_party/scout_description" \
  --packages-select thermalnav_demo thermalnav_active thermalnav_gazebo scout_description \
  --build-base "$ROOT/build" --install-base "$ROOT/install" \
  --parallel-workers "${BUILD_WORKERS:-2}" --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=OFF "$@"
