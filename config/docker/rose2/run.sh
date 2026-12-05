#!/usr/bin/env bash
# Runtime is offline: pinned source and dependencies are installed at image build time.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
data="${ROSE2_DATA:-$ROOT/log/rose2_initial}"
container="${ROSE2_TEST_CONTAINER:-thermalnav_rose2_validation_${UID}}"
image="${ROSE2_BASE_IMAGE:-thermal_dete_explore-rose2:local}"
if [[ "$(docker image inspect "$image" --format '{{index .Config.Labels "thermalnav.rose2.preinstalled"}}' 2>/dev/null)" != 1 ]]; then
  echo "ROSE2 image is missing preinstalled dependencies. Run: bash $ROOT/config/docker/build.sh rose2" >&2
  exit 2
fi
mkdir -p "$data/inputs" "$data/results"
if docker container inspect "$container" >/dev/null 2>&1; then
  echo "Test container $container already exists; stop its owning test first." >&2; exit 2
fi
cleanup() {
  docker rm -f "$container" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
docker run -d --name "$container" --label thermalnav.temporary=rose2 --network none \
 -e "ROSE2_READY_TOKEN=${ROSE2_READY_TOKEN:-$container}" \
 --tmpfs /rose_work:rw,exec,size=1536m --tmpfs /tmp:rw,exec,size=512m \
 --mount "type=bind,source=$ROOT/config/docker/rose2,target=/rose_tools,readonly" \
 --mount "type=bind,source=$data/inputs,target=/rose_inputs,readonly" \
 --mount "type=bind,source=$data/results,target=/rose_results" \
 --entrypoint /bin/bash "$image" -c 'sleep infinity' >/dev/null
docker exec "$container" chmod 1777 /rose_work /tmp
if [[ "${1:-}" == --serve ]]; then
 docker exec --user "$(id -u):$(id -g)" \
  -e MPLBACKEND=Agg -e MPLCONFIGDIR=/tmp/matplotlib -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -e ROSE2_SOURCE_ROOT=/opt/rose2/upstream "$container" bash -c \
  'source /opt/ros/noetic/setup.bash; export PYTHONPATH=/opt/rose2/deps:$PYTHONPATH; exec python3 /rose_tools/server.py' &
 service_pid=$!
 wait "$service_pid"
 exit $?
fi
frames=("$@")
[[ ${#frames[@]} -gt 0 ]] || frames=(frame_005 frame_011 frame_020)
for frame in "${frames[@]}"; do
 [[ "$frame" =~ ^frame_[0-9]+$ ]] || { echo 'Invalid frame name' >&2; exit 2; }
 timeout 120 docker exec --user "$(id -u):$(id -g)" \
  -e MPLBACKEND=Agg -e MPLCONFIGDIR=/tmp/matplotlib -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -e ROSE2_SOURCE_ROOT=/opt/rose2/upstream "$container" bash -c \
  'source /opt/ros/noetic/setup.bash; export PYTHONPATH=/opt/rose2/deps:$PYTHONPATH; exec python3 /rose_tools/segment.py --inputs /rose_inputs --results /rose_results --frame "$1"' test "$frame"
done
