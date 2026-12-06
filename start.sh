#!/usr/bin/env bash
# Mainline: SCOUT + ROSE2 + RACER region route + asynchronous C++ thermal NBV.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
smooth_navigation="${SMOOTH_NAVIGATION:-true}"
dry_run=false
args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-vlm|--mock-vlm) echo 'VLM production support has been retired; use the Detection-Aware mainline.' >&2; exit 2 ;;
        --no-vlm) shift ;; # Compatibility with existing experiment commands.
        --dry-run) dry_run=true; shift ;;
        --simulator) export THERMALNAV_SIMULATOR="${2:?gazebo or external required}"; args+=("$1" "$2"); shift 2 ;;
        --scene) export THERMALNAV_SCENE="${2:?scene required}"; args+=("$1" "$2"); shift 2 ;;
        --robot) export ROBOT_TYPE="${2:?robot required}"; args+=("$1" "$2"); shift 2 ;;
        --nbv-mode)
            [[ "${2:-}" == target_aware ]] || { echo 'This launcher requires --nbv-mode target_aware; geometry-only launch has been retired.' >&2; exit 2; }
            shift 2 ;;
        -h|--help)
            cat <<'HELP'
Usage: bash start_gazebo.sh [options] | bash start_isaacsim.sh [options]
Gazebo: launch the simulator, then wait for ROS inputs before starting algorithms.
Isaac Sim: only subscribe to an already-running simulator, then start algorithms.
Compatibility: bash start.sh [--simulator gazebo|external] [options]
Default: SCOUT MINI, small_house, ROSE2, RACER region route, asynchronous C++ NBV,
         v1_b thermal utility, smooth tracking, GUI, VLM disabled, sim rate 0.6.
Options: --gui|--headless; --scene small_house|teaching_building;
         --stage sensors|mapping|coverage|navigation|exploration;
         --console off|events|verbose; --robot-config YAML; --simulator gazebo|external;
         --prepare-small-house; --build.
--dry-run: generate the resolved configuration without ROS/Docker/API calls.
Ctrl+C stops this run and retains its logs.
HELP
            exit 0 ;;
        *) args+=("$1"); shift ;;
    esac
done
case "$smooth_navigation" in true|false) ;; *) echo 'SMOOTH_NAVIGATION must be true or false.' >&2; exit 2 ;; esac
export NBV_MODE=target_aware
export THERMALNAV_SCENE="${THERMALNAV_SCENE:-small_house}"
export ROBOT_TYPE="${ROBOT_TYPE:-scout_mini}"
export SIM_REAL_TIME_FACTOR="${SIM_REAL_TIME_FACTOR:-0.6}"
export REGION_SEGMENTATION_BACKEND="${REGION_SEGMENTATION_BACKEND:-rose2}"
# Deferred-region retry can take 30 seconds; leave termination to Ctrl+C by default.
export THERMALNAV_IDLE_SECONDS="${THERMALNAV_IDLE_SECONDS:-0}"
base_config="${TARGET_CONFIG_FILE:-$ROOT/ros2_pkgs/thermalnav_active/config/target_aware.yaml}"
# Immutable configuration names keep concurrent launch attempts from changing
# the configuration being read by an already-starting run. No credentials here.
TARGET_CONFIG_FILE="$(/usr/bin/python3 - "$ROOT" "$base_config" "$smooth_navigation" <<'PY'
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import yaml

root, source, smooth = sys.argv[1:]
cfg = yaml.safe_load(Path(source).read_text())
if not isinstance(cfg, dict):
    raise ValueError('target configuration must be a mapping')
# Old experiment configurations may contain provider options; they never activate a runtime.
for key in list(cfg):
    if key.startswith(('event_', 'vlm_')) or key in ('base_url','api_style','model','max_output_tokens','max_requests_per_run','timeout_seconds'):
        cfg.pop(key)
cfg['region_by_region_enabled']=True
scan=dict(cfg.get('initial_scan',{}))
if os.environ.get('INITIAL_SCAN') is not None:scan['enabled']=os.environ['INITIAL_SCAN'].lower()=='true'
if os.environ.get('INITIAL_SCAN_ANGULAR_VELOCITY') is not None:scan['angular_velocity']=float(os.environ['INITIAL_SCAN_ANGULAR_VELOCITY'])
if os.environ.get('INITIAL_SCAN_TIMEOUT_S') is not None:scan['timeout_s']=float(os.environ['INITIAL_SCAN_TIMEOUT_S'])
cfg['initial_scan']=scan
search=dict(cfg.get('search_belief',{}))
if os.environ.get('SEARCH_BELIEF_ENABLED') is not None:
    flag=os.environ['SEARCH_BELIEF_ENABLED'].lower()
    if flag not in ('true','false'):raise ValueError('SEARCH_BELIEF_ENABLED must be true or false')
    search['enabled']=flag=='true'
detection=dict(cfg.get('detection_shadow',{}))
if os.environ.get('DETECTION_SHADOW_ENABLED') is not None:
    flag=os.environ['DETECTION_SHADOW_ENABLED'].lower()
    if flag not in ('true','false'):raise ValueError('DETECTION_SHADOW_ENABLED must be true or false')
    detection['enabled']=flag=='true'
if detection.get('enabled',False):search.update(enabled=True,execution_tracking=True)
if os.environ.get('MOCK_SEARCH_SENSOR_CONFIG'):search.update(enabled=True,mock_enabled=True,execution_tracking=True)
cfg['detection_shadow']=detection
cfg['search_belief']=search
hybrid=dict(cfg.get('hybrid_world',{}))
if os.environ.get('HYBRID_WORLD_ENABLED') is not None:
    flag=os.environ['HYBRID_WORLD_ENABLED'].lower()
    if flag not in ('true','false'):raise ValueError('HYBRID_WORLD_ENABLED must be true or false')
    hybrid['enabled']=flag=='true'
if os.environ.get('HYBRID_PROFILE'):
    profile=os.environ['HYBRID_PROFILE']
    if profile not in ('occupancy','visibility','thermal','belief','utility'):raise ValueError('invalid HYBRID_PROFILE')
    hybrid.update(thermal=profile in ('thermal','belief','utility'),belief=profile in ('visibility','thermal','belief','utility'),shadow=profile=='utility',update_belief=profile in ('belief','utility'))
if os.environ.get('HYBRID_RESOLUTION_M'):hybrid['resolution_m']=float(os.environ['HYBRID_RESOLUTION_M'])
if os.environ.get('HYBRID_THREADS'):hybrid['threads']=int(os.environ['HYBRID_THREADS'])
if int(hybrid.get('threads',4))<1:raise ValueError('HYBRID_THREADS must be positive')
if hybrid.get('resolution_m',.1) not in (.05,.1,.2):raise ValueError('HYBRID_RESOLUTION_M must be .05, .1 or .2')
if not hybrid.get('shadow_mode',True):raise ValueError('3D utility is shadow-only')
cfg['hybrid_world']=hybrid
if hybrid.get('enabled',False) and hybrid.get('shadow',True):
    detection.update(enabled=True,shadow_mode=True)
    search.update(enabled=True,execution_tracking=True)
    cfg['detection_shadow']=detection
    cfg['search_belief']=search
if os.environ.get('THERMALNAV_SIMULATOR','gazebo') not in ('gazebo','external'):raise ValueError('invalid simulator')
if os.environ.get('THERMALNAV_SIMULATOR')=='external' and os.environ.get('MOCK_SEARCH_SENSOR_CONFIG'):raise ValueError('external mode cannot use scene-ground-truth mock sensor')
cfg['forward_near_fill_enabled']=os.environ.get('FORWARD_NEAR_FILL','true').lower()=='true'
backend=os.environ.get('NBV_BACKEND',cfg.get('nbv_backend','python'))
if backend not in ('python','cpp'):raise ValueError('NBV_BACKEND must be python or cpp')
threads=int(os.environ.get('NBV_CPP_THREADS','4'))
if threads not in (1,2,4,8):raise ValueError('NBV_CPP_THREADS must be 1, 2, 4 or 8')
cfg.update(nbv_backend=backend,nbv_cpp_threads=threads,nbv_async=os.environ.get('NBV_ASYNC',str(backend=='cpp')).lower()=='true')
if hybrid.get('enabled',False) and hybrid.get('shadow',True) and (backend!='cpp' or not cfg['nbv_async']):raise ValueError('3D shadow requires existing asynchronous C++ NBV')
prefetch=os.environ.get('NBV_PREFETCH_ENABLED',str(cfg.get('nbv_prefetch_enabled',False))).lower()
if prefetch not in ('true','false'):raise ValueError('NBV_PREFETCH_ENABLED must be true or false')
cfg['nbv_prefetch_enabled']=prefetch=='true'
if os.environ.get('NBV_PREFETCH_VARIANT','v2')!='v2':raise ValueError('Only Prefetch V2 is maintained; use NBV_PREFETCH_ENABLED=false for OFF')
cfg['nbv_prefetch_variant']='v2'
if cfg['nbv_prefetch_enabled'] and not cfg['nbv_async']:raise ValueError('NBV prefetch requires NBV_ASYNC=true')
cfg['region_route_mode']=os.environ.get('REGION_ROUTE_MODE',cfg.get('region_route_mode','baseline'))
if cfg['region_route_mode'] not in ('baseline','racer_route_v1'):raise ValueError('REGION_ROUTE_MODE must be baseline or racer_route_v1')
if cfg['region_route_mode']=='racer_route_v1' and not (os.environ.get('STABLE_REGION_TRACKING','true').lower()=='true'):raise ValueError('racer_route_v1 requires stable region tracking')
cfg['thermal_centric_mode']=os.environ.get('THERMAL_CENTRIC_MODE',cfg.get('thermal_centric_mode','baseline'))
if cfg['thermal_centric_mode'] not in ('baseline','v1_a','v1_b'):raise ValueError('THERMAL_CENTRIC_MODE must be baseline, v1_a or v1_b')
cfg['efficiency_fix_enabled']=os.environ.get('EFFICIENCY_FIX','true').lower()=='true'
cfg['stable_region_tracking_enabled']=os.environ.get('STABLE_REGION_TRACKING','true').lower()=='true'
if os.environ.get('REGION_SEGMENTATION_BACKEND'):cfg['region_segmentation_backend']=os.environ['REGION_SEGMENTATION_BACKEND']
if os.environ.get('ROSE2_DATA'):cfg['rose2_bridge_directory']=os.environ['ROSE2_DATA']
if cfg.get('region_segmentation_backend')=='rose2':cfg.setdefault('rose2_bridge_directory',str(Path(root)/'.runtime/rose2_online'))
cfg['smooth_navigation_enabled']=smooth=='true'
content = yaml.safe_dump(cfg, sort_keys=True)
directory = Path(root) / '.runtime'
directory.mkdir(parents=True, exist_ok=True)
destination = directory / ('target_aware_' + hashlib.sha256(content.encode()).hexdigest()[:16] + '.yaml')
if not destination.exists():
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=directory, prefix='.target_aware_', delete=False) as stream:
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
echo "ThermalNav: Detection-Aware research mainline"
echo "Simulator: ${THERMALNAV_SIMULATOR:-gazebo} (gazebo=owned simulation; external=subscribe only)"
echo "Config: $TARGET_CONFIG_FILE"
utility_mode="$(/usr/bin/python3 -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1])).get("thermal_centric_mode","baseline"))' "$TARGET_CONFIG_FILE")"
compute_mode="$(/usr/bin/python3 -c 'import sys,yaml; c=yaml.safe_load(open(sys.argv[1])); print("nbv="+c["nbv_backend"],"async="+str(c["nbv_async"]).lower(),"route="+c["region_route_mode"])' "$TARGET_CONFIG_FILE")"
display_scene="$THERMALNAV_SCENE"; display_rate="$SIM_REAL_TIME_FACTOR"
if [[ "${THERMALNAV_SIMULATOR:-gazebo}" == external ]]; then display_scene=external; display_rate=external; fi
echo "Mainline: $compute_mode utility=$utility_mode scene=$display_scene robot=$ROBOT_TYPE region=$REGION_SEGMENTATION_BACKEND smooth=$smooth_navigation sim_rate=$display_rate"
/usr/bin/python3 - "$TARGET_CONFIG_FILE" <<'PYCFG'
import sys,yaml
c=yaml.safe_load(open(sys.argv[1]));s=c.get('search_belief',{})
print('Research:', 'search='+str(s.get('enabled',False)).lower(), 'mock='+str(s.get('mock_enabled',False)).lower(), 'detection_shadow='+str(c.get('detection_shadow',{}).get('enabled',False)).lower(), 'prefetch='+str(c.get('nbv_prefetch_enabled',False)).lower())
PYCFG
if [[ "$dry_run" == true ]]; then
    printf 'Command: bash %q' "$ROOT/scripts/launch_scout.sh"
    if ((${#args[@]})); then printf ' %q' "${args[@]}"; fi
    printf '\n'
    exit 0
fi
exec bash "$ROOT/scripts/launch_scout.sh" "${args[@]}"
