#!/usr/bin/env bash
# Run every stage after a capture, in order, and stop at the first failure.
#
# Usage (from the valve_rgb_poc folder):
#   bash scripts/run_all.sh                         # config.yaml, default COLMAP settings
#   bash scripts/run_all.sh config.yaml low_texture # plain backgrounds: more SIFT features
#
# Exit codes of each step: 0 = ok, 3 = ok with warnings (it continues), anything else = stop.
# The whole output is also saved to logs/run_all_<time>.log (in the config's logs folder).

set -u
cd "$(dirname "$0")/.."
CFG="${1:-config.yaml}"
PROFILE="${2:-}"
PY="${PYTHON:-python3}"
LOGDIR=$("$PY" -c "import sys,yaml,pathlib;c=yaml.safe_load(open('$CFG'));print(pathlib.Path('$CFG').resolve().parent/c['paths']['logs'])")
mkdir -p "$LOGDIR"
LOG="$LOGDIR/run_all_$(date +%Y%m%d_%H%M%S).log"

step() {
  local name="$1"; shift
  echo "=== $name: $* ===" | tee -a "$LOG"
  "${PY}" "$@" 2>&1 | tee -a "$LOG"
  local code=${PIPESTATUS[0]}
  if [ "$code" -eq 0 ]; then
    echo "--- $name: OK" | tee -a "$LOG"
  elif [ "$code" -eq 3 ]; then
    echo "--- $name: OK WITH WARNINGS (read the [WARN] lines above)" | tee -a "$LOG"
  else
    echo "--- $name: FAILED (exit $code). Stopped here. Full log: $LOG" | tee -a "$LOG"
    exit "$code"
  fi
  echo | tee -a "$LOG"
}

step "1 import"  scripts/import_captures.py  --config "$CFG" --force
step "2 check"   scripts/check_images.py     --config "$CFG"
if [ -n "$PROFILE" ]; then
  step "3 colmap" scripts/run_colmap.py      --config "$CFG" --force --profile "$PROFILE"
else
  step "3 colmap" scripts/run_colmap.py      --config "$CFG" --force
fi
# Stop if too few images registered: later stages would only produce noise.
REG=$("$PY" -c "import json,yaml,pathlib;c=yaml.safe_load(open('$CFG'));r=json.load(open(pathlib.Path('$CFG').resolve().parent/c['paths']['logs']/'gate2_reconstruction.json'));print(r['sparse']['registered_images'],r['images_captured'])")
set -- $REG
if [ "$1" -lt $(( ($2 * 6 + 9) / 10 )) ]; then
  echo "--- only $1 of $2 images registered (< 60%). Stopped." | tee -a "$LOG"
  echo "    Next: rerun with the low_texture profile, or recapture with more texture around the valve." | tee -a "$LOG"
  exit 3
fi
step "4 align"    scripts/align_to_robot.py   --config "$CFG"
step "5 fuse"     scripts/fuse_labels.py      --config "$CFG"
step "6 axis"     scripts/estimate_axis.py    --config "$CFG"
step "7 contacts" scripts/grasp_candidates.py --config "$CFG"
step "8 metrics"  scripts/evaluate.py         --config "$CFG"
if [ -n "${SPLAT:-}" ]; then
  if [ -x .venv-splat/bin/python ]; then
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
    PY=.venv-splat/bin/python step "9 splat (optional, rendering only)" scripts/gaussian_splat.py --config "$CFG"
  else
    echo "--- SPLAT set but .venv-splat not found: see README_SPLAT.md" | tee -a "$LOG"
  fi
fi
echo "All stages done. Figures: results/gate4_axis.png, results/gate5_candidates.png; table: results/metrics.md" | tee -a "$LOG"
echo "Full log: $LOG"
