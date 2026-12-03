#!/usr/bin/env bash
# Create the 'ragslam' venv at <workspace>/venv and build the package (Ubuntu 22.04 + ROS 2 Humble).
# usage: bash src/ragslam/scripts/setup_venv.sh      (from the workspace root, e.g. ~/ragslam)
set -eo pipefail   # no -u: ROS setup.bash reads unset variables
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$WS"
source /opt/ros/humble/setup.bash
# system site-packages: rclpy, tf2_ros, message types come from /opt/ros
python3 -m venv --system-site-packages --prompt ragslam venv
touch venv/COLCON_IGNORE
grep -q PYTHONNOUSERSITE venv/bin/activate || cat >> venv/bin/activate <<'EOT'

# ragslam: keep ~/.local packages (numpy 2, other torch builds) out of this venv
export PYTHONNOUSERSITE=1
EOT
sed -i 's/^deactivate () {$/deactivate () {\n    unset PYTHONNOUSERSITE/' venv/bin/activate
source venv/bin/activate
pip install -q --upgrade pip
# --ignore-installed: never let packages in ~/.local satisfy requirements
pip install -q --ignore-installed -r src/ragslam/requirements.txt
python -m colcon build --symlink-install
echo "done. Next: source src/ragslam/scripts/env.sh"
