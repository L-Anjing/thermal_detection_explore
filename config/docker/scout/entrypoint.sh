#!/bin/bash
set -e
source /opt/ros/humble/setup.bash
source /workspace/thermalnav/install/setup.bash
exec "$@"
