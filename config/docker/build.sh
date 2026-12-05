#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
base="${SCOUT_BASE_IMAGE:-thermal_dete_explore-scout-base:humble}"
case "${1:-scout}" in
 scout) shift || true
   if ! docker image inspect "$base" >/dev/null 2>&1; then bash "$0" scout-base "$@"; fi
   exec docker build --progress=plain --build-arg "SCOUT_BASE_IMAGE=$base" -f "$ROOT/config/docker/scout/Dockerfile" -t "${SCOUT_IMAGE:-thermal_dete_explore-scout:local}" "$@" "$ROOT" ;;
 scout-base) shift || true
   exec docker build --progress=plain -f "$ROOT/config/docker/scout/base.Dockerfile" -t "$base" "$@" "$ROOT" ;;
 rose2)
   shift || true
   exec docker build --progress=plain --build-arg "PIP_INDEX_URL=${ROSE2_PIP_INDEX_URL:-https://pypi.org/simple}" -f "$ROOT/config/docker/rose2/Dockerfile" -t "${ROSE2_BASE_IMAGE:-thermal_dete_explore-rose2:local}" "$@" "$ROOT" ;;
 all) bash "$0" scout; exec bash "$0" rose2 ;;
 *) echo 'Usage: bash config/docker/build.sh [scout|scout-base|rose2|all]' >&2; exit 2 ;;
esac
