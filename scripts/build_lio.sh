#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FASTLIO_WS="${FASTLIO_WS:-$ROOT/.runtime/lio}"
LIVOX_DRIVER_SRC="${LIVOX_DRIVER_SRC:-$ROOT/ros2_pkgs/third_party/livox_ros_driver2}"
test -f "$ROOT/ros2_pkgs/fast_lio/package.xml" || { echo 'Run git submodule update --init --recursive' >&2; exit 2; }
# Build a patched source copy; never dirty the pinned Git submodule.
mkdir -p "$FASTLIO_WS/src/fast_lio"
FASTLIO_WS="$(cd "$FASTLIO_WS" && pwd)"
LIVOX_DRIVER_SRC="$(cd "$LIVOX_DRIVER_SRC" && pwd)"
python3 - "$ROOT/ros2_pkgs/fast_lio" "$FASTLIO_WS/src/fast_lio" <<'COPY'
import shutil,sys
shutil.copytree(sys.argv[1],sys.argv[2],dirs_exist_ok=True,
                ignore=shutil.ignore_patterns('.git','build','install','log','__pycache__'))
COPY
patch --batch -p1 -d "$FASTLIO_WS/src/fast_lio" < "$ROOT/patches/fastlio_gazebo_timestamp.patch"
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/humble/setup.bash
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
exec colcon --log-base "$FASTLIO_WS/log" build \
  --base-paths "$FASTLIO_WS/src/fast_lio" "$LIVOX_DRIVER_SRC" \
  --packages-select livox_ros_driver2 fast_lio \
  --build-base "$FASTLIO_WS/build" --install-base "$FASTLIO_WS/install" \
  --parallel-workers 2 --cmake-args -DROS_EDITION=ROS2 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
