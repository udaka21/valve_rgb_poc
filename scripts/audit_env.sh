#!/usr/bin/env bash
# Environment setup: read-only environment audit. Changes nothing on the system.
# Usage: bash scripts/audit_env.sh   (from the repository root)
# Writes logs/environment.txt and prints the same text.

set -u
cd "$(dirname "$0")/.."
mkdir -p logs
OUT=logs/environment.txt

run() {
  echo "\$ $*"
  if command -v "$1" >/dev/null 2>&1 || [[ "$1" == *"/"* ]]; then
    timeout 60 "$@" 2>&1 | head -n 40
  else
    echo "[missing] $1 not found"
  fi
  echo
}

{
  echo "=== valve_rgb_poc environment audit: $(date -Iseconds) ==="
  echo
  run lsb_release -a
  run uname -a
  run nvidia-smi
  run nvcc --version
  run python3 --version
  echo "\$ command -v colmap"; command -v colmap || echo "[missing] colmap"; echo
  if command -v colmap >/dev/null 2>&1; then
    echo "\$ colmap help (first lines; shows version and CUDA)"
    colmap help 2>&1 | head -n 8; echo
    echo "\$ colmap feature_extractor -h | grep -i gpu"
    colmap feature_extractor -h 2>&1 | grep -i -E "gpu|camera_params|camera_model" | head -n 10; echo
    echo "\$ colmap patch_match_stereo -h (dense needs CUDA)"
    colmap patch_match_stereo -h 2>&1 | head -n 5; echo
  else
    echo "\$ apt-cache policy colmap"; apt-cache policy colmap 2>&1 | head -n 8; echo
  fi
  echo "\$ python3 package versions (system python)"
  python3 - <<'PY'
import importlib
for m in ["numpy", "scipy", "cv2", "yaml", "matplotlib", "PIL", "open3d", "torch", "pytest"]:
    try:
        mod = importlib.import_module(m)
        extra = ""
        if m == "torch":
            extra = f" cuda_available={mod.cuda.is_available()}"
        print(f"{m:10s} {getattr(mod, '__version__', '?')}{extra}")
    except Exception as e:
        print(f"{m:10s} MISSING ({type(e).__name__})")
PY
  echo
  run df -h .
  run free -h
  echo "\$ RealSense tools"; command -v rs-enumerate-devices || echo "[missing] rs-enumerate-devices"; echo
  echo "\$ existing pipeline (read only)"
  VP=../Valve_Pipeline
  if [ -d "$VP" ]; then
    (cd "$VP" && git log -1 --format='Valve_Pipeline commit %h %cd %s' 2>/dev/null)
    ls -1 "$VP"/cmake-build-release/valve_pipeline/valve_pipeline "$VP"/build/valve_pipeline 2>/dev/null || echo "valve_pipeline binary: not found in build folders"
    ls -1 "$VP"/*.torchscript "$VP"/*.pt 2>/dev/null
    ls -1d "$VP"/realsense_captures/S0* 2>/dev/null
    ls -1 "$VP"/calibration/T_ee_camera.txt "$VP"/calibration/valve_gt_*.txt 2>/dev/null
  else
    echo "[missing] $VP"
  fi
  echo
  echo "\$ this repository"
  git log -1 --format='valve_rgb_poc commit %h %cd' 2>/dev/null || echo "valve_rgb_poc: not a git repository yet"
} | tee "$OUT"

echo
echo "Saved to $OUT"
