# Procedure: from a new capture to the results

Sections A and B need the separate capture software (`Valve_Pipeline`) and the robot, which are not part of this repository. The R01 data in this repository were produced this way; to rerun the pipeline on R01, follow [Installation and usage](README.md#5-installation-and-usage) in the README instead.

The commands below assume that `Valve_Pipeline` and this repository are cloned side by side in the same parent folder.

## A. Capture (the operator moves the arm; the scripts never do)

1. The valve is isolated, depressurised and clamped, with the lever at one angle. Neither the valve nor the robot base is touched until the session ends, and the hand-eye calibration and camera bracket are not changed during it.
2. **Texture.** Place busy, static objects behind and around the valve (printed paper, boxes, cables, a chessboard). Plain boards and white surfaces give COLMAP too few features: in an early capture with a plain background, 433 SIFT features per image were found on average and structure-from-motion failed, whereas a textured background gave 838 and succeeded.
3. Terminal 1, from the `Valve_Pipeline` folder, with a new session name each time (R02, R03, ...):
   ```bash
   ./cmake-build-release/valve_pipeline/valve_pipeline --camera realsense --gt-source kinova \
       --hand-eye calibration/T_ee_camera.txt --joint-offsets calibration/jaco_joint_offsets.txt \
       --valve-model models/TK-25A --output realsense_captures/R02 --tag R02
   ```
4. Terminal 2, from this repository's root (live coverage monitor):
   ```bash
   python3 scripts/capture_monitor.py --session ../Valve_Pipeline/realsense_captures/R02 --watch 3
   ```
5. For each view: move, stop, wait 1 s, then press SPACE once in the live window. Retake views marked `[ROBOT MOVING]` and views that are too dark. Aim for about 10° between neighbouring views at 0.35–0.50 m, the whole valve in frame, three heights (level, 10–35° down, more than 35° down), and close views of the body. Stop when the monitor reports READY or the reachable range is covered, then press Q.

## B. RGB-D reference (a separate modality, for evaluation only)

From the `Valve_Pipeline` folder:
```bash
./cmake-build-release/valve_pipeline/valve_fuse_gt realsense_captures/R02 --tag R02 --valve-model models/TK-25A
```
Expected: most captures used, fit RMS about 3 mm. This writes `calibration/valve_gt_R02.txt` in `Valve_Pipeline`.

## C. Point the configuration at the session

In `config.yaml`, change two lines to the same session name:
```yaml
  source_session: ../Valve_Pipeline/realsense_captures/R02
  valve_gt: ../Valve_Pipeline/calibration/valve_gt_R02.txt
```
Optionally, after measuring with calipers:
```yaml
  measured_lengths_m: {lever_length: 0.100, body_diameter: 0.044}
```

## D. Run all stages

From this repository's root:
```bash
bash scripts/run_all.sh config.yaml               # or: bash scripts/run_all.sh config.yaml low_texture
```
The script stops at the first failure and saves the full output to `logs/run_all_<time>.log`.

## E. What to check after each step

| Step | Output to inspect | Expected | If not |
|---|---|---|---|
| 1 import | printed counts | all views imported, with poses and masks | recapture with `--camera realsense` |
| 2 check | `results/gate1_montage.jpg` | valve sharp; masks on body and lever | retake dark or blurred views |
| 3 reconstruction | "registered" line | more than 80 % of images, reprojection error below 1 px | use the `low_texture` profile, recapture with more texture, or section F |
| 4 alignment | position residual | median of a few mm, most cameras inliers | many outliers in one time block suggest the calibration changed during the session |
| 5 label fusion | `results/gate3_overlays/` | coloured points on body and lever | check the masks in the montage |
| 6 axis | `results/gate4_axis.png`, status | `ok`; stem direction a few degrees from the reference | review the `[WEAK]` and `[NOTE]` lines |
| 7 contacts | `results/gate5_candidates.png` | several kept candidates on the lever | the rejection reasons are printed |
| 8 metrics | `results/metrics.md` | experimental results summary | N/A rows state what is missing |

A single step can be run with `python3 scripts/<step>.py --config config.yaml` (add `--force` to the import or reconstruction step to redo it). Each step needs only the steps above it.

## F. Alternative reconstruction when COLMAP cannot register enough images

Camera poses are initialised using robot kinematics in this alternative reconstruction method. The RGB feature matches are triangulated with the arm's camera poses, the poses are refined by bundle adjustment (intrinsics fixed), the model is aligned back to the arm poses (the residual shows how far the images moved the cameras), and dense multi-view stereo is run on all posed images if COLMAP has CUDA:
```bash
python3 scripts/triangulate_known_poses.py --config config.yaml      # add --no-bundle-adjust to keep the arm poses
python3 scripts/fuse_labels.py      --config config.yaml
python3 scripts/estimate_axis.py    --config config.yaml
python3 scripts/grasp_candidates.py --config config.yaml
python3 scripts/evaluate.py         --config config.yaml
```
The reconstruction input remains RGB only.

## G. COLMAP with CUDA

Dense multi-view stereo needs COLMAP built with CUDA (the Ubuntu package has no CUDA). After building COLMAP from source, add its executable folder to the PATH so that `colmap` runs it, for example in `~/.bashrc`:

```bash
export PATH="/path/to/colmap/build/src/colmap/exe:$PATH"
```

Alternatively, set `colmap.binary` in `config.yaml` to the full path of the executable. Check the installation with `colmap help | head -3`, which should report the version and CUDA support. Then rerun from `run_colmap.py --force` (or section F); dense reconstruction runs automatically.
