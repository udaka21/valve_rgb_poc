# Procedure: from a new capture to the result figures

## A. Capture (operator moves the arm; scripts never do)

1. Valve isolated, depressurised, clamped; lever at one angle. Do not touch it or the robot base
   until the session ends. Do not recalibrate hand-eye or touch the camera bracket during it.
2. **Texture:** put busy, static things behind and around the valve (newspaper, printed photos,
   boxes, cables, the chessboard). Plain boards, white paper and whiteboards give COLMAP too few
   features (R01: 433 features per image, failed; S03 shelves: 838, worked).
3. Terminal 1 (Valve_Pipeline folder), new session name each time (R02, R03, ...):
   ```bash
   cd ~/Documents/GitHub/Valve_Pipeline
   ./cmake-build-release/valve_pipeline/valve_pipeline --camera realsense --gt-source kinova \
       --hand-eye calibration/T_ee_camera.txt --joint-offsets calibration/jaco_joint_offsets.txt \
       --valve-model models/TK-25A --output realsense_captures/R02 --tag R02
   ```
4. Terminal 2 (live coverage):
   ```bash
   cd ~/Documents/GitHub/valve_rgb_poc
   python3 scripts/capture_monitor.py --session ../Valve_Pipeline/realsense_captures/R02 --watch 3
   ```
5. Per view: move, stop, wait 1 s, click the live window, SPACE once. Retake `[ROBOT MOVING]` and
   too-dark views. About 10 deg between neighbouring views, 0.35-0.50 m, whole valve in frame,
   three heights (below/level, 10-35 deg down, > 35 deg down), plus close views of the brass body.
   Stop at READY (or when the reachable range is covered), press Q.

## B. RGB-D reference (separate modality, for comparison only)

```bash
cd ~/Documents/GitHub/Valve_Pipeline
./cmake-build-release/valve_pipeline/valve_fuse_gt realsense_captures/R02 --tag R02 --valve-model models/TK-25A
```
Check: most captures used, RMS about 3 mm. Writes `calibration/valve_gt_R02.txt`.

## C. Point the config at the session

In `config.yaml` change two lines (same session name in both):
```yaml
  source_session: ../Valve_Pipeline/realsense_captures/R02
  valve_gt: ../Valve_Pipeline/calibration/valve_gt_R02.txt
```
Optional, after measuring with calipers:
```yaml
  measured_lengths_m: {lever_length: 0.100, body_diameter: 0.044}
```

## D. Run everything

```bash
cd ~/Documents/GitHub/valve_rgb_poc
bash scripts/run_all.sh config.yaml               # or: bash scripts/run_all.sh config.yaml low_texture
```
It stops at the first failure and saves the whole output to `logs/run_all_<time>.log`.

## E. What to check after each step

| Step | Look at | Good | If not |
|---|---|---|---|
| 1 import | printed counts | all views imported, poses and masks for all | webcam error: recapture with `--camera realsense` |
| 2 check | `results/gate1_montage.jpg` | valve sharp, masks on body and lever | retake dark/blurry views |
| 3 colmap | "registered" line | > 80% of images, error < 1 px | `low_texture` profile; recapture with more texture; or fallback F |
| 4 align | position residual | median a few mm, most cameras inliers | many outliers in one time block = calibration changed mid-session |
| 5 fuse | `results/gate3_overlays/` | coloured points on body and lever | check masks in the montage |
| 6 axis | `results/gate4_axis.png`, status | ok; stem direction a few deg from the reference | read the [WEAK]/[NOTE] lines |
| 7 contacts | `results/gate5_candidates.png` | several kept candidates on the lever | rejections say why |
| 8 metrics | `results/metrics.md` | the table for the slide | N/A rows say what is missing |

Running one step by hand: `python3 scripts/<step>.py --config config.yaml` (add `--force` to
import or colmap to redo them). Each step only needs the steps above it.

## F. Fallback when COLMAP cannot register enough images

Triangulate the RGB feature matches from the arm's camera poses, refine the poses by bundle
adjustment (intrinsics fixed), align back to the arm poses (the residual shows how far the images
moved the cameras), and run dense MVS on all posed images if COLMAP has CUDA:
```bash
python3 scripts/triangulate_known_poses.py --config config.yaml      # add --no-bundle-adjust to keep arm poses
python3 scripts/fuse_labels.py      --config config.yaml
python3 scripts/estimate_axis.py    --config config.yaml
python3 scripts/grasp_candidates.py --config config.yaml
python3 scripts/evaluate.py         --config config.yaml
```
Reconstruction input stays RGB only. Say on any slide that the poses were initialised from the arm.

## G. Using the CUDA build of COLMAP

After building it (for example in ~/Documents/GitHub/colmap_cuda), put the build on your PATH so that
`colmap` runs it, e.g. in `~/.bashrc`:

```bash
export PATH="$HOME/Documents/GitHub/colmap_cuda/build/src/colmap/exe:$PATH"
```

(or set `colmap.binary` in `config.yaml` to the full path of the executable). Check with `colmap help | head -3` (it should show 4.2.1 with CUDA).
Then rerun from `run_colmap.py --force` (or section F). Dense MVS then runs automatically.
