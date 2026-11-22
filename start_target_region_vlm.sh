#!/usr/bin/env bash
# Mainline: SCOUT + Small House + ROSE2 + Target/Region/Event VLM.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
backend="${EVENT_VLM_BACKEND:-http}"
smooth_navigation="${SMOOTH_NAVIGATION:-true}"
dry_run=false
args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mock-vlm) backend=mock; shift ;;
        --dry-run) dry_run=true; shift ;;
        --scene) export THERMALNAV_SCENE="${2:?scene required}"; args+=("$1" "$2"); shift 2 ;;
        --robot) export ROBOT_TYPE="${2:?robot required}"; args+=("$1" "$2"); shift 2 ;;
        --nbv-mode)
            [[ "${2:-}" == target_aware ]] || { echo 'This launcher requires --nbv-mode target_aware; use start.sh for baseline.' >&2; exit 2; }
            shift 2 ;;
        -h|--help)
            cat <<'HELP'
Usage: bash start_target_region_vlm.sh [--mock-vlm] [--dry-run] [start.sh options]
Starts Target-Aware + Region-by-Region + event-triggered VLM.
Real VLM loads config/vlm_local.sh automatically; environment values take priority.
--mock-vlm: deterministic local VLM; no API key or network request.
--dry-run: generate configuration and show the command without launching ROS/Docker.
Default: small_house, SCOUT MINI, ROSE2, smoothing/lookahead, real VLM, GUI.
VLM_MAX_REQUESTS=-1: unlimited event requests; SIM_REAL_TIME_FACTOR=0.6.
Original baseline: bash start.sh
Overrides: --scene teaching_building; SMOOTH_NAVIGATION=false; REGION_SEGMENTATION_BACKEND=baseline.
HELP
            exit 0 ;;
        *) args+=("$1"); shift ;;
    esac
done
case "$backend" in http|mock) ;; *) echo 'EVENT_VLM_BACKEND must be http or mock.' >&2; exit 2 ;; esac
case "$smooth_navigation" in true|false) ;; *) echo 'SMOOTH_NAVIGATION must be true or false.' >&2; exit 2 ;; esac
if [[ "$backend" == http && -f "$ROOT/config/vlm_local.sh" ]]; then
    source "$ROOT/config/vlm_local.sh"
fi
if [[ "$backend" == http && "$dry_run" == false && -z "${DASHSCOPE_API_KEY:-}" ]]; then
    echo 'DASHSCOPE_API_KEY is not set. Set it in config/vlm_local.sh, export it, or use --mock-vlm.' >&2
    exit 2
fi

export NBV_MODE=target_aware SEMANTIC_MODE=geometry_only SEMANTIC_ENABLED=false
export THERMALNAV_SCENE="${THERMALNAV_SCENE:-small_house}"
export ROBOT_TYPE="${ROBOT_TYPE:-scout_mini}"
export SIM_REAL_TIME_FACTOR="${SIM_REAL_TIME_FACTOR:-0.6}"
export REGION_SEGMENTATION_BACKEND="${REGION_SEGMENTATION_BACKEND:-rose2}"
export VLM_MAX_REQUESTS="${VLM_MAX_REQUESTS:--1}"
# Deferred-region retry can take 30 seconds; leave termination to Ctrl+C by default.
export THERMALNAV_IDLE_SECONDS="${THERMALNAV_IDLE_SECONDS:-0}"
base_config="${TARGET_CONFIG_FILE:-$ROOT/ros2_pkgs/thermalnav_active/config/target_aware.yaml}"
# Immutable configuration names keep concurrent launch attempts from changing
# the configuration being read by an already-starting run. No credentials here.
TARGET_CONFIG_FILE="$(/usr/bin/python3 - "$ROOT" "$base_config" "$backend" "$smooth_navigation" <<'PY'
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import yaml

root, source, backend, smooth = sys.argv[1:]
cfg = yaml.safe_load(Path(source).read_text())
if not isinstance(cfg, dict):
    raise ValueError('target configuration must be a mapping')
cfg.update(region_by_region_enabled=True, event_vlm_enabled=True, event_vlm_backend=backend)
scan=dict(cfg.get('initial_scan',{}))
if os.environ.get('INITIAL_SCAN') is not None:scan['enabled']=os.environ['INITIAL_SCAN'].lower()=='true'
if os.environ.get('INITIAL_SCAN_ANGULAR_VELOCITY') is not None:scan['angular_velocity']=float(os.environ['INITIAL_SCAN_ANGULAR_VELOCITY'])
if os.environ.get('INITIAL_SCAN_TIMEOUT_S') is not None:scan['timeout_s']=float(os.environ['INITIAL_SCAN_TIMEOUT_S'])
cfg['initial_scan']=scan
cfg['forward_near_fill_enabled']=os.environ.get('FORWARD_NEAR_FILL','true').lower()=='true'
cfg['thermal_centric_mode']=os.environ.get('THERMAL_CENTRIC_MODE',cfg.get('thermal_centric_mode','baseline'))
if cfg['thermal_centric_mode'] not in ('baseline','v1_a','v1_b'):raise ValueError('THERMAL_CENTRIC_MODE must be baseline, v1_a or v1_b')
cfg['efficiency_fix_enabled']=os.environ.get('EFFICIENCY_FIX','true').lower()=='true'
cfg['stable_region_tracking_enabled']=os.environ.get('STABLE_REGION_TRACKING','true').lower()=='true'
cfg['vlm_multimodal_enabled']=os.environ.get('VLM_MULTIMODAL','true').lower()=='true'
cfg['vlm_region_shadow_mode']=os.environ.get('VLM_REGION_SHADOW_MODE','true').lower()=='true'
if os.environ.get('VLM_MAX_REQUESTS') is not None:cfg['max_requests_per_run']=int(os.environ['VLM_MAX_REQUESTS'])
if os.environ.get('REGION_SEGMENTATION_BACKEND'):cfg['region_segmentation_backend']=os.environ['REGION_SEGMENTATION_BACKEND']
if os.environ.get('ROSE2_DATA'):cfg['rose2_bridge_directory']=os.environ['ROSE2_DATA']
if cfg.get('region_segmentation_backend')=='rose2':cfg.setdefault('rose2_bridge_directory',str(Path(root)/'.runtime/rose2_online'))
cfg['smooth_navigation_enabled']=smooth=='true'
content = yaml.safe_dump(cfg, sort_keys=True)
directory = Path(root) / '.runtime'
directory.mkdir(parents=True, exist_ok=True)
destination = directory / ('target_region_vlm_' + hashlib.sha256(content.encode()).hexdigest()[:16] + '.yaml')
if not destination.exists():
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=directory, prefix='.target_region_vlm_', delete=False) as stream:
            temp_path = stream.name
            stream.write(content)
        os.replace(temp_path, destination)
    finally:
        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink()
print(destination)
PY
)"
export TARGET_CONFIG_FILE
echo "Target-Aware + Region + Event VLM ($backend)"
echo "Config: $TARGET_CONFIG_FILE"
utility_mode="$(/usr/bin/python3 -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1])).get("thermal_centric_mode","baseline"))' "$TARGET_CONFIG_FILE")"
echo "Defaults: utility=$utility_mode scene=$THERMALNAV_SCENE robot=$ROBOT_TYPE region=$REGION_SEGMENTATION_BACKEND smooth=$smooth_navigation sim_rate=$SIM_REAL_TIME_FACTOR VLM_limit=$VLM_MAX_REQUESTS"
if [[ "$dry_run" == true ]]; then
    printf 'Command: bash %q' "$ROOT/start.sh"
    if ((${#args[@]})); then printf ' %q' "${args[@]}"; fi
    printf '\n'
    exit 0
fi
exec bash "$ROOT/start.sh" "${args[@]}"
