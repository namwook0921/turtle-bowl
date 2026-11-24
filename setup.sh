#!/usr/bin/env bash
# Create a Python venv with MuJoCo and run a quick smoke test.
# macOS / Linux:  bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python -c "import mujoco; print('mujoco', mujoco.__version__)"
python -c "from sim import Config, run_trial; from scene import RobotParams; \
r = run_trial(Config('smoke', 'servo', robot=RobotParams(attachment='pendulum'))); \
print('smoke test ball speed %.2f m/s, pins down %d' % (r['v_ball_max'], r['pins_down']))"
echo "OK. Next: python experiments.py 100 && python plots.py"
echo "Viewer: python view.py bat   (or: servo, spring, ram, cover)"
