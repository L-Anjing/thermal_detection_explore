#!/usr/bin/env bash
# Own Gazebo startup; start the shared algorithms only after ROS inputs are ready.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export THERMALNAV_SIMULATOR=gazebo
exec bash "$ROOT/scripts/start_common.sh" "$@" --simulator gazebo
