# Pipeline design notes (original working README)

RGB-only multiview reconstruction of a valve with a JACO-mounted RealSense colour camera,
3D part labels from the existing body/handle segmentation, and (next stages) a candidate
rotation axis and task-oriented contact candidates. Preliminary proof of concept for the
University of Birmingham Co-AIMS interview; a rigid articulated test object, not a cable loom.

**Reconstruction input is RGB only.** Depth from the RealSense is never used to build the model.
The robot arm's camera poses are used for metric scale and the robot frame (see Gate 2), and the
existing RGB-D multiview ground truth (`valve_fuse_gt`) is used only as a separately labelled
reference of a different modality.

## Reused from Valve_Pipeline (read only, never modified)

| What | Where |
|---|---|
| Capture (arm-guided, SPACE per view, operator supervised) | `valve_pipeline` binary, writes `realsense_captures/<session>/capture_*/` |
| RGB image | `color.png` (raw, not the LIME-enhanced `processing.png`) |
| Segmentation (YOLOv8s → padded ROI → RASE-UNet, labels 0/1/2) | `mask_body.png`, `mask_handle.png`, `prob_*.tiff` (same 640×480 grid) |
| Colour intrinsics | `metadata.json` → `camera.intrinsics` (fx, fy, ppx, ppy; no distortion stored) |
| Camera pose in the robot base frame | `pose_log.csv` → `cam_base_*` (JACO kinematics × hand-eye `T_ee_camera`) |
| Independent reference (RGB-D) | `calibration/valve_gt_<tag>.txt` from `valve_fuse_gt` |

Because the masks were produced on exactly the images we reconstruct, and the intrinsics are held
fixed (PINHOLE), no re-inference or undistortion is needed for label fusion.

**Step-by-step procedure for a new capture: [PROCEDURE.md](../PROCEDURE.md).** After capturing, one
command runs every stage: `bash scripts/run_all.sh config.yaml` (add `low_texture` for plain scenes).

## Stages and commands (run from this folder)

```bash
# Gate 0: read-only environment audit -> logs/environment.txt
bash scripts/audit_env.sh

# Geometry environment (only if Gate 0 shows numpy/opencv/yaml missing for system python3)
python3 -m venv .venv-geometry && source .venv-geometry/bin/activate
python -m pip install -r requirements.txt

# Capture (operator moves the arm; run from the Valve_Pipeline folder), with the live monitor in a 2nd terminal
python3 scripts/capture_monitor.py --session ../Valve_Pipeline/realsense_captures/R01 --watch 3

# Gate 1: import a capture session, check images
python3 scripts/import_captures.py --config config.yaml          # images/, static_masks/, logs/manifest.json
python3 scripts/check_images.py --config config.yaml             # results/gate1_montage.jpg, logs/gate1_report.json

# Gate 2: COLMAP (sparse; dense only if COLMAP has CUDA), then metric scale + robot frame
python3 scripts/run_colmap.py --config config.yaml               # work/, logs/gate2_reconstruction.json
python3 scripts/align_to_robot.py --config config.yaml           # work/alignment.json, results/*_base.ply

# Gate 3: fuse 2D labels into 3D
python3 scripts/fuse_labels.py --config config.yaml              # results/valve_semantic.ply, body/handle/unknown.ply

# Gate 4: stem axis hypothesis (lever plane + body cylinder), compared with the RGB-D reference
python3 scripts/estimate_axis.py --config config.yaml            # results/axis.json, gate4_axis.png, axis_markers.ply

# Gate 5: contact candidates on the lever (geometry only; collision and IK unchecked)
python3 scripts/grasp_candidates.py --config config.yaml         # results/candidates.csv, gate5_candidates.png

# Metrics table from all gates (N/A where a reference is missing)
python3 scripts/evaluate.py --config config.yaml                 # results/metrics.json, metrics.md

# Optional: Gaussian splatting for renders and an orbit video (separate .venv-splat; README_SPLAT.md)
python scripts/gaussian_splat.py --config config.yaml           # inside .venv-splat; rendering only

# Tests (synthetic data only, never mixed with experimental results)
python3 -m pytest -q tests
```

Exit codes: 0 pass, 3 pass with warnings (read them), 2 failed check or bad input.

| Stage | Depends on | Acceptance check |
|---|---|---|
| Gate 0 | – | environment recorded; COLMAP present (CUDA build or not) |
| Gate 1 | capture session | images readable, one size, sharpness/overlap flagged, poses and masks counted, montage looked at |
| Gate 2 | Gate 1, COLMAP | most images registered, reprojection error ≈ < 1 px, alignment residuals small (mm, deg) |
| Gate 3 | Gate 2 | body and handle both present, overlays look right, unknown fraction explained |
| Gate 4 | Gate 3 | status ok (plane RMS, body coverage and radius stability, stem-flow gap); error vs RGB-D reference |
| Gate 5 | Gate 4 | candidates on observed lever surface; rejections explained; collision and IK marked unchecked |

## The valve

The scanned valve is the KITZ TK-25A **ball valve with a lever** (the instruction document's
globe-valve handwheel steps are replaced by their lever equivalent). `config.yaml` points at the
new session **R01**; S03 (100 older views of the same valve) is an offline fallback.

Gate 4 (stem axis): the lever blade plane gives the stem direction n (oriented body → lever);
the body is fitted as a cylinder whose axis lies perpendicular to n (flow axis); the stem line
passes through the lever pivot (tail end + 15 mm, TK-25A); the ball centre is the closest point of
the flow axis to that line. Checks: plane RMS, body coverage, bootstrap radius stability, and the
stem-to-flow-axis gap. It is a geometric hypothesis, not motion-validated kinematics.

Gate 5 (contacts): positions along the observed lever (clear of the hub), lever arm r, turning
direction n × (p − foot)/r (ideal torque r·F per newton, not the valve's real or safe torque),
clearance to body/background points, nearby unknown fraction, support and agreement. The score
S = 0.30 C + 0.25 A + 0.25 K + 0.20 Q uses illustrative weights; K (IK) is unavailable, so it is
left out and the rest renormalised, and every row records that basis.

## Metric scale

`alignment.method: robot_poses` fits X_base = s R X_colmap + t from the COLMAP camera centres to
the recorded camera positions (RANSAC + Umeyama). It reports per-camera position residuals (mm)
and orientation residuals (deg), which combine SfM, arm kinematics and hand-eye error. No valve
dimension is used, so a caliper-measured length can still serve as an independent check.
Without robot poses use `manual_scale` (metres per unit from a measured reference) or `none`
(arbitrary units: no metric reach or clearance may be computed).

## Safety and scope

The scripts never command the robot. New views are captured with the existing `valve_pipeline`
under operator supervision, with the valve isolated, depressurised and fixed. No grasp or turning
is executed. Thresholds in `config.yaml` are proposed starting values, not validated ones.

## Files

```
config.yaml            all paths, class mapping, camera model, thresholds
scripts/audit_env.sh   Gate 0
scripts/capture_monitor.py   live coverage check during capture (read only)
scripts/import_captures.py, check_images.py          Gate 1
scripts/run_colmap.py, align_to_robot.py             Gate 2
scripts/fuse_labels.py                               Gate 3
scripts/estimate_axis.py                             Gate 4
scripts/grasp_candidates.py, evaluate.py             Gate 5, metrics
scripts/gaussian_splat.py                            optional: Gaussian splatting renders (README_SPLAT.md)
scripts/vrp/           library: config, io (COLMAP text, depth maps, PLY), geometry, fusion, axis, contacts
tests/                 synthetic tests (projection, occlusion, voting, alignment, file formats, plumbing)
logs/RUN_LOG.md        what was run, what was observed
```
