#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 scripts/real2sim/stage_eval.py
# Exclude all recorded camera feeds and robot command traces.
tar --exclude='__pycache__' --exclude='*.pyc' -czf outputs/home-fit/ora-4090.tar.gz \
  ora_sim/ora_eval_scene scripts/real2sim/{ora_eval.py,ora_video.py,bottle_sim.py,rtx_run.sh} \
  ora/{__init__.py,robot/*.py,robot/yamctl.c,playground/{__init__.py,presets.py,stations/yam_real.py}} \
  serving/sglang/omni_yam/{__init__.py,kinematics.py,data} LICENSE NOTICE
