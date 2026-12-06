#!/usr/bin/env bash
# Shared ROS environment for owned Gazebo or subscribe-only external Isaac Sim.
set -eo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
export ROBOT_TYPE="${ROBOT_TYPE:-scout_mini}"

export HEADLESS="${HEADLESS:-false}" ACTIVE_STAGE="${ACTIVE_STAGE:-exploration}"
export THERMALNAV_SCENE="${THERMALNAV_SCENE:-small_house}" NBV_MODE=target_aware
export EXPLORATION_POLICY=exploration THERMALNAV_CONSOLE="${THERMALNAV_CONSOLE:-events}"
export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/thermalnav_ros}"
export FASTRTPS_DEFAULT_PROFILES_FILE="$ROOT/ros2_pkgs/thermalnav_active/config/fastdds_udp.xml"
export FASTDDS_DEFAULT_PROFILES_FILE="$FASTRTPS_DEFAULT_PROFILES_FILE"
while [[ $# -gt 0 ]]; do
 case "$1" in
  --simulator) export THERMALNAV_SIMULATOR="${2:?gazebo or external required}"; shift 2 ;;
  --robot) export ROBOT_TYPE="${2:?robot type required}"; shift 2 ;;
  --robot-config) export ROBOT_CONFIG_FILE="${2:?YAML path required}"; shift 2 ;;
  --headless) export HEADLESS=true; shift ;;
  --gui) export HEADLESS=false; shift ;;
  --scene) export THERMALNAV_SCENE="${2:?scene required}"; shift 2 ;;
  --stage) export ACTIVE_STAGE="${2:?stage required}"; shift 2 ;;
  --nbv-mode) export NBV_MODE="${2:?mode required}"; shift 2 ;;
  --console) export THERMALNAV_CONSOLE="${2:?console mode required}"; shift 2 ;;
  --policy) [[ "${2:-}" == exploration ]] || { echo 'Only the exploration mainline is maintained.' >&2; exit 2; }; shift 2 ;;
  --active) shift ;;
  --build) exec bash "$ROOT/config/docker/build.sh" scout ;;
  --prepare-small-house) exec /usr/bin/python3 "$ROOT/scripts/prepare_small_house.py" --download ;;
  -h|--help) echo 'Usage: bash start_gazebo.sh | bash start_isaacsim.sh [--robot scout_mini] [--gui|--headless] [--scene small_house|teaching_building] [--stage sensors|mapping|coverage|navigation|exploration] [--nbv-mode target_aware] [--robot-config YAML] [--build]'; exit 0 ;;
  *) echo "Unknown option: $1" >&2; exit 2 ;;
 esac
done
case "${THERMALNAV_SIMULATOR:-gazebo}" in gazebo|external) ;; *) echo 'Invalid simulator' >&2; exit 2 ;; esac
case "$ROBOT_TYPE" in scout_mini) ;; *) echo 'Supported: scout_mini' >&2; exit 2 ;; esac
export ROBOT_CONFIG_FILE="${ROBOT_CONFIG_FILE:-$ROOT/config/robot_${ROBOT_TYPE}.yaml}"
case "$HEADLESS" in true|false) ;; *) echo 'Invalid HEADLESS' >&2; exit 2 ;; esac
case "$THERMALNAV_SCENE" in small_house|teaching_building) ;; *) echo 'Invalid scene' >&2; exit 2 ;; esac
case "$ACTIVE_STAGE" in sensors|mapping|coverage|navigation|exploration) ;; *) echo 'Invalid stage' >&2; exit 2 ;; esac
case "$NBV_MODE" in target_aware) ;; *) echo 'Invalid NBV mode' >&2; exit 2 ;; esac
case "$THERMALNAV_CONSOLE" in off|events|verbose) ;; *) echo 'Invalid console mode' >&2; exit 2 ;; esac
if [[ "$HEADLESS" == false && -z "${XAUTHORITY:-}" && -r "/run/user/$(id -u)/gdm/Xauthority" ]]; then
 export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
fi
: "${TARGET_CONFIG_FILE:?Use bash start_gazebo.sh or bash start_isaacsim.sh to prepare the configuration}"
source /opt/ros/humble/setup.bash
source "$ROOT/install/local_setup.bash"
exec /usr/bin/python3 "$ROOT/scripts/scout_runtime.py"
