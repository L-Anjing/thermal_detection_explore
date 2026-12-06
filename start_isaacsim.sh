#!/usr/bin/env bash
# Subscribe to an existing Isaac Sim session; never start or stop the simulator.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export THERMALNAV_SIMULATOR=external
export HEADLESS="${HEADLESS:-false}"
export SCOUT_RVIZ="${SCOUT_RVIZ:-true}"
# Isaac's interactive preset shows the 3D thermal world; official NBV stays v1_b.
export HYBRID_WORLD_ENABLED="${HYBRID_WORLD_ENABLED:-true}"
export HYBRID_PROFILE="${HYBRID_PROFILE:-thermal}"
exec bash "$ROOT/scripts/start_common.sh" "$@" --simulator external
