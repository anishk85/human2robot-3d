# Source this, don't run it:   source activate.sh
#
# Why this file exists: /opt/ros/humble sets PYTHONPATH globally from your
# .bashrc. That path contains a Pinocchio built against numpy 1.x, which
# segfaults under numpy 2. It shadows the conda env even when the env is
# active. So we clear it.
#
# Consequence: inside this shell you do NOT have ROS 2. That is intentional.
# For hardware work later, open a separate terminal and don't source this.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate mpc
unset PYTHONPATH

export MPC_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PYTHONPATH="$MPC_ROOT"

echo "env: mpc  |  python: $(python -c 'import sys;print(sys.version.split()[0])')  |  ROS masked"
