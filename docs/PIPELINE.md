# Pipeline methodology

This document describes each stage of the pipeline in more detail than the [README](../README.md). The reconstruction uses RGB images only. RealSense depth is never used to build the model; the RGB-D reference pose and the CAD model are used only for evaluation.

## Inputs

The inputs are produced by the author's capture and segmentation pipeline (`Valve_Pipeline`), which is part of ongoing research and not included in this repository; its segmentation models are not released. For R01 the inputs are included in imported form.

| Input | Source | In this repository |
|---|---|---|
| RGB images | raw colour images (not the contrast-enhanced versions) | `images/` |
| 2D part masks and probabilities | YOLOv8s detection, padded region of interest, RASE-UNet segmentation; labels 0 background, 1 body, 2 lever | `static_masks/` |
| Colour intrinsics | RealSense colour intrinsics (fx, fy, cx, cy; no distortion stored) | `logs/manifest.json` |
| Camera pose of each image in the robot base frame | arm kinematics combined with the hand-eye calibration | `logs/manifest.json` |
| RGB-D reference pose | CAD model fitted to the merged depth clouds of the session | `calibration/valve_gt_R01.txt` |
| CAD model | parametric model of the valve | `models/TK-25A/` |

Because the masks were computed on the same images and the intrinsics are held fixed (pinhole model), no re-segmentation or undistortion is needed for label fusion.

## Stages

| Stage | Script | Main outputs |
|---|---|---|
| Environment setup | `scripts/audit_env.sh` | `logs/environment.txt` |
| Data preparation | `scripts/import_captures.py`, `scripts/check_images.py` | `images/`, `static_masks/`, `logs/manifest.json`, `results/gate1_montage.jpg` |
| 3D reconstruction and metric alignment | `scripts/run_colmap.py`, `scripts/align_to_robot.py` | `work/`, `work/alignment.json`, `results/sparse_base.ply`, `results/dense_base.ply` |
| Semantic label fusion | `scripts/fuse_labels.py` | `results/valve_semantic.ply`, `results/body.ply`, `results/handle.ply`, `results/fusion_votes.npz` |
| Geometric axis estimation | `scripts/estimate_axis.py` | `results/axis.json`, `results/gate4_axis.png` |
| Contact candidate generation | `scripts/grasp_candidates.py` | `results/candidates.csv`, `results/gate5_candidates.png` |
| Metrics | `scripts/evaluate.py` | `results/metrics.json`, `results/metrics.md` |

Some output file names keep the stage numbers used during development (for example `gate4_axis.png`); they are unchanged so that saved results and scripts stay consistent.

`bash scripts/run_all.sh config.yaml [low_texture]` runs every stage in order, starting from a capture session, and stops at the first failure. Each script exits with 0 (pass), 3 (pass with warnings) or 2 (failed check or invalid input).

### 3D reconstruction

`run_colmap.py` runs COLMAP feature extraction, exhaustive matching and incremental mapping with the intrinsics fixed, then dense multi-view stereo (patch-match stereo and fusion) when COLMAP is built with CUDA. The `low_texture` profile extracts more SIFT features and relaxes the initial-pair requirements; the R01 results use it.

### Metric alignment

COLMAP reconstructs up to an unknown similarity. `align_to_robot.py` estimates X_base = s R X_colmap + t between the COLMAP camera centres and the camera positions recorded by the arm, by Umeyama's method inside RANSAC. It reports per-camera position residuals (mm) and orientation residuals (degrees), which combine reconstruction, kinematic and hand-eye errors. No valve dimension is used, so measured lengths remain independent checks. Without arm poses, `manual_scale` (metres per model unit from a measured reference) or `none` (arbitrary units) can be selected in `config.yaml`.

### Alternative: reconstruction initialised with arm poses

`triangulate_known_poses.py` uses the camera poses recorded by the arm instead of the poses estimated by COLMAP. It triangulates the RGB feature matches with these poses, optionally refines them by bundle adjustment with fixed intrinsics, and runs dense multi-view stereo. It is a fallback for scenes where structure-from-motion fails; its accuracy is bounded by the kinematic and hand-eye error. The input is still RGB only.

### Semantic label fusion

Each 3D point is projected into every image. An observation counts only if the point is inside the image and visible, tested against the MVS depth maps (or, without them, a point z-buffer) with a relative and an absolute depth tolerance. Visible observations cast votes for the 2D label, weighted by the segmentation probability. Images without a mask cast no votes. A point receives the winning label if it has at least `min_views` votes (default 3) and the winner holds at least `min_agreement` of the vote weight (default 0.70); otherwise it is labelled unknown. Agreement measures multi-view consistency, not accuracy.

### Geometric axis estimation

- **Stem direction:** the normal of a RANSAC plane fitted to the lever points, oriented from the body towards the lever.
- **Flow axis:** a cylinder fitted to the body points, with its axis constrained to be perpendicular to the stem direction (one-dimensional search over the axis direction, then a robust circle fit of the cross-section).
- **Stem position:** by default (`origin_method: body_mid`) the stem line passes through the middle of the body along the flow axis, which assumes a symmetric two-ended body. This point is also taken as the ball centre. The alternative `lever_pivot` places the stem at the observed lever tail plus a fixed offset (15 mm for this valve); it fails when only part of the lever is reconstructed. Both stem lines are always computed and their disagreement is reported.
- **Reliability check:** the status is `weak` if the lever plane has too few inliers or a high RMS, the body cylinder has too few inliers, the body is seen over too small an arc of its circumference, or the bootstrap standard deviation of the body radius is too large. Notes are added when the two stem lines disagree or the lever is observed over less than 60 % of its expected length. The check does not test the stem position against an independent cue.

The axis is a static geometric estimate, not an articulation model learned from motion.

### Contact candidate generation

Candidate positions are sampled along the observed lever, clear of the hub and the tip. For each position: the lever arm r (distance to the stem axis), the turning direction n × (p − foot) / r (right-hand rule about the stem axis), the clearance to the nearest body or background point, the fraction of unknown points nearby, and the label support and agreement. The score S = 0.30 C + 0.25 A + 0.25 K + 0.20 Q uses illustrative weights; the kinematic term K requires inverse kinematics, which is not used, so it is left out and the remaining weights are renormalised. The ideal torque relationship r·F is reported per newton; it is not a measured or safe valve torque. Collision checking and gripper fit are not evaluated.

## Evaluation conventions

- **Stem direction error:** angle between the estimated and reference stem vectors, both directed from body to lever (0° to 180°).
- **Flow axis error:** angle between undirected lines (0° to 90°).
- **Stem line distance:** perpendicular distance from the reference ball centre to the estimated stem line.
- **Lever length and body diameter errors:** against the catalogue lever length (100 mm) and the caliper-measured hexagon across flats (38 mm) in `config.yaml`.
- **CAD distances:** from each labelled point to the nearest CAD surface of the same part, with the CAD placed at the reference pose (see `scripts/experiments/cad_accuracy.py`).

## Optional: Gaussian splatting

`gaussian_splat.py` trains 3D Gaussians on the posed images, initialised from the dense cloud, and renders novel views with the axis and contacts overlaid. Every 8th image is held out for PSNR and SSIM. These figures describe rendering quality only; no geometric measurement uses the splat. Setup: [README_SPLAT.md](../README_SPLAT.md).

## Safety and scope

The scripts never command the robot. Images were captured with separate software under operator supervision, with the valve isolated, depressurised and fixed. No grasp or turning was executed. The thresholds in `config.yaml` are proposed starting values, not validated ones.
