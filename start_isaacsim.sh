#!/usr/bin/env bash
# Subscribe to an existing Isaac Sim session; never start or stop the simulator.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export THERMALNAV_SIMULATOR=external
exec bash "$ROOT/start.sh" "$@" --simulator external
