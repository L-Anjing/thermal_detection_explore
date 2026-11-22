#!/usr/bin/env bash
# No image build. All downloads/dependencies live in RAM and disappear on EXIT.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
data="${ROSE2_DATA:-$ROOT/log/rose2_initial}"
container="${ROSE2_TEST_CONTAINER:-thermalnav_rose2_validation_${UID}}"
image="${ROSE2_BASE_IMAGE:-thermal_dete_explore-rose2:local}"
mkdir -p "$data/results"
if docker container inspect "$container" >/dev/null 2>&1; then
  echo "Test container $container already exists; stop its owning test first." >&2; exit 2
fi
cleanup() {
  local status=$?
  if [[ "$status" != 0 ]]; then
    docker exec "$container" bash -c 'if [[ -f /rose_work/pip.log ]]; then tail -20 /rose_work/pip.log; fi' >&2 2>/dev/null || true
  fi
  docker rm -f "$container" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
proxy_args=()
for name in HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy; do
 [[ -z "${!name:-}" ]] || proxy_args+=(-e "$name")
done
docker run -d --name "$container" --label thermalnav.temporary=rose2 --network host \
 "${proxy_args[@]}" \
 --tmpfs /rose_work:rw,exec,size=1536m --tmpfs /tmp:rw,exec,size=512m \
 --mount "type=bind,source=$ROOT/config/docker/rose2,target=/rose_tools,readonly" \
 --mount "type=bind,source=$data/inputs,target=/rose_inputs,readonly" \
 --mount "type=bind,source=$data/results,target=/rose_results" \
 --entrypoint /bin/bash "$image" -c 'sleep infinity' >/dev/null
pip_wheel="${ROSE2_PIP_WHEEL:-/usr/share/python-wheels/pip-22.0.2-py3-none-any.whl}"
if [[ -r "$pip_wheel" ]]; then
 # docker cp writes beneath this tmpfs on some daemon versions; stream into it.
 docker exec -i "$container" sh -c 'cat > /rose_work/pip.whl' < "$pip_wheel"
fi
timeout "${ROSE2_SETUP_TIMEOUT_SECONDS:-300}" docker exec \
 -e "PIP_INDEX_URL=${ROSE2_PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}" \
 "$container" bash -c 'set -e
 python3 /rose_tools/fetch_source.py /rose_work/upstream
 python3 /rose_tools/compat.py /rose_work/upstream
 if [[ -f /rose_work/pip.whl ]]; then
   python3 -c '\''import zipfile; zipfile.ZipFile("/rose_work/pip.whl").extractall("/rose_work/pip_tools")'\''
   export PYTHONPATH=/rose_work/pip_tools
 else
   timeout 90 python3 -c '\''import urllib.request; open("/rose_work/get-pip.py", "wb").write(urllib.request.urlopen("https://bootstrap.pypa.io/pip/3.8/get-pip.py", timeout=30).read())'\''
   python3 /rose_work/get-pip.py --no-cache-dir --target /rose_work/pip_tools >/rose_work/pip.log 2>&1
   export PYTHONPATH=/rose_work/pip_tools
 fi
 mkdir -p /rose_work/pip_tmp
 TMPDIR=/rose_work/pip_tmp python3 -m pip install --no-compile --no-cache-dir --only-binary=:all: --target /rose_work/deps -r /rose_tools/requirements.txt >>/rose_work/pip.log 2>&1
 chmod 1777 /rose_work /tmp
' &
bootstrap_pid=$!
wait "$bootstrap_pid"
if [[ "${1:-}" == --serve ]]; then
 docker exec --user "$(id -u):$(id -g)" \
  -e MPLBACKEND=Agg -e MPLCONFIGDIR=/tmp/matplotlib -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -e ROSE2_SOURCE_ROOT=/rose_work/upstream "$container" bash -c \
  'source /opt/ros/noetic/setup.bash; export PYTHONPATH=/rose_work/deps:$PYTHONPATH; exec python3 /rose_tools/server.py' &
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
  -e ROSE2_SOURCE_ROOT=/rose_work/upstream "$container" bash -c \
  'source /opt/ros/noetic/setup.bash; export PYTHONPATH=/rose_work/deps:$PYTHONPATH; exec python3 /rose_tools/segment.py --inputs /rose_inputs --results /rose_results --frame "$1"' test "$frame"
done
