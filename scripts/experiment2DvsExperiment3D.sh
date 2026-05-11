#!/bin/bash
# Experiment 2D-vs-3D: the headline MorphoNAS-3DM comparison.
# Generates matched 2D/3D config pairs from the STUB configs, runs all of them,
# then produces the comparison report and plots.
# Runs from the project root regardless of where you invoke it from.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/experiment_2d_vs_3d.py \
    --generate-configs --run-experiments --analyze \
    --num-configs=10 --num-runs=10 --seed=42
