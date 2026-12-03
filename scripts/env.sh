# source this:  source ~/ragslam/src/ragslam/scripts/env.sh
case $- in *u*) _RAGSLAM_U=1; set +u;; esac   # ROS setup.bash breaks under nounset
_WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source /opt/ros/humble/setup.bash
source "$_WS/venv/bin/activate"
source "$_WS/install/setup.bash"
unset _WS
if [ -n "${_RAGSLAM_U:-}" ]; then set -u; fi; unset _RAGSLAM_U
