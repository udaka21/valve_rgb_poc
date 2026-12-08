# RGB-Based 3D Reconstruction and Contact Estimation for Robotic Manipulation

This repository presents a preliminary RGB-based 3D perception pipeline for estimating the geometry, part structure and manipulation contact candidates of an articulated object.

Experiments were conducted using a Kinova JACO robotic arm equipped with an Intel RealSense camera. A lever ball valve was selected as the experimental object.

The pipeline combines multi-view reconstruction using COLMAP, semantic label fusion, geometric axis estimation and contact candidate generation.

The objective is to investigate how reconstructed 3D geometry can support task-oriented robotic manipulation.

The current implementation focuses on perception and geometric estimation. Physical grasping and manipulation have not yet been evaluated.

![Pipeline stages on the R01 session](experiments/R01/pipeline_figure/pipeline_stages.png)

## 1. Overview

- **Input:** 62 RGB images of one valve (session R01), the camera pose of each image recorded by the arm, and 2D part masks (body, lever).
- **Output:** a metric 3D point cloud in the robot base frame with part labels, an estimate of the stem (rotation) axis and the flow axis, and geometric contact candidates on the lever.
- **Evaluation:** against an RGB-D reference pose and a CAD model of the valve, both used only as references.
- **Status:** a research prototype tested on one object and one capture session. The validation experiments completed so far are listed in [Experimental results](#4-experimental-results).

## 2. Methodology

| Stage | Script | Method |
|---|---|---|
| Environment setup | `audit_env.sh` | Records the OS, GPU, CUDA, COLMAP and Python versions (read only) |
| Data preparation | `import_captures.py`, `check_images.py` | Imports images, masks and camera poses from a capture session; checks sharpness, duplicates and coverage |
| 3D reconstruction and metric alignment | `run_colmap.py`, `align_to_robot.py` | COLMAP structure-from-motion and dense multi-view stereo on the RGB images, with fixed pinhole intrinsics. Metric scale and the robot frame come from a similarity transform (Umeyama with RANSAC) between the COLMAP camera centres and the camera positions recorded by the arm |
| Semantic label fusion | `fuse_labels.py` | Each 3D point is projected into every image; visible views (MVS depth maps, or a z-buffer) cast probability-weighted votes from the 2D masks. A label is kept if it has enough observing views (default 3) and agreement (default 0.70) |
| Geometric axis estimation | `estimate_axis.py` | Stem direction: normal of a RANSAC plane fitted to the lever blade, oriented from body to lever. Flow axis: a cylinder fitted to the body, perpendicular to the stem. Stem position: the middle of the body (`body_mid`, default); `lever_pivot` (lever tail plus an offset) is an alternative |
| Contact candidate generation | `grasp_candidates.py` | Positions along the observed lever with lever arm and turning direction, scored by clearance, accessibility and label confidence (the kinematic term is left out because no inverse kinematics is used). These are geometric candidates, not validated grasps |

The RGB-D reference and the CAD model are never inputs to the reconstruction; they are used only to evaluate it. An alternative reconstruction initialised with the arm's camera poses instead of COLMAP's (`triangulate_known_poses.py`) is provided as a fallback when structure-from-motion fails. Optional Gaussian splatting (`gaussian_splat.py`) produces renders only and is not used for any measurement.

Details of each stage: [docs/PIPELINE.md](docs/PIPELINE.md).

## 3. Experimental setup

| | |
|---|---|
| Robot and camera | Kinova JACO arm; Intel RealSense colour camera, 640×480; pinhole model with the RealSense colour intrinsics, held fixed |
| Object | KITZ TK-25A brass ball valve with lever (catalogue lever length 100 mm), fixed and depressurised |
| Data (R01) | 62 RGB views over a 167° arc; camera poses from arm kinematics and hand-eye calibration |
| 2D masks | From a separate segmentation pipeline (YOLOv8s detection followed by a RASE-UNet segmentation network); not included here |
| References | RGB-D pose estimate (CAD model fitted to depth; stated σ 4.3 mm, 1.0°) and the CAD model |
| Software | Ubuntu 24.04.5, NVIDIA RTX 5080 (driver 595.58.03), CUDA 12.8, COLMAP 4.2.1 with CUDA, Python 3.12.3; exact package versions in `requirements-lock.txt` |

## 4. Experimental results

**Main result (62 images):**

| Measure | Result |
|---|---|
| Images registered by COLMAP | 62 / 62, mean reprojection error 0.95 px |
| Camera position residual, COLMAP vs arm | median 2.8 mm |
| Stem direction error vs RGB-D reference | 5.3° |
| Distance from reference ball centre to estimated stem line | 8.5 mm |
| Lever length / body diameter error vs catalogue and caliper values | +2.4 mm / −0.8 mm |
| Median distance to the CAD surface at the reference pose | body 1.54 mm, lever 2.00 mm |
| Contact candidates | 8 proposed, 8 kept (geometric criteria only) |
| Dense MVS time | 544 s |

![Stem axis estimate](results/gate4_axis.png)

**Validation experiments** on the existing R01 data (no new data, no robot motion). Full results: [experiments/R01/REPORT.md](experiments/R01/REPORT.md).

| Experiment | Status | Main finding |
|---|---|---|
| View count | Done: 3 random draws each of 24, 32 and 48 images; 1 draw of 8 and 16 | 8 and 16 images: no axis. 24 images: one draw in three gave a wrong stem axis while the reliability check reported `ok`. 32 and 48 images: stem direction within 10.1° and 5.5° in all draws. The stem line passed 8–26 mm from the reference ball centre |
| Viewpoint coverage | Pending | Subsets defined, not yet run |
| Label-fusion ablation | Done | Minimum observing views has minimal effect up to 16. An agreement threshold of 0.8 gives a 30.9 mm stem-line error while the check still reports `ok` |
| Accuracy against CAD | Done | Median 1.54 mm (body) and 2.00 mm (lever); completeness within 5 mm 67 % and 54 % |
| Gaussian splatting rendering | Done (PSNR, SSIM); LPIPS pending | PSNR 24.8 dB, SSIM 0.90 on 8 held-out views. This is rendering quality, not geometric accuracy |

In the tested R01 subsets, 32 views recovered the stem direction, whereas 24 views produced an unreliable estimate. Further trials are required to establish a reliable minimum view count.

**Conventions.** The stem direction error is the angle between directed vectors (both pointing from body to lever), from 0° to 180°; a value above 90° means the estimated axis points the wrong way. The flow axis error is the angle between undirected lines (0° to 90°). Errors are disagreements with the RGB-D reference, which is itself an estimate, so differences below its stated uncertainty cannot be resolved.

![Label-fusion ablation](experiments/R01/fusion_ablation/fusion_ablation.png)

## 5. Installation and usage

Requirements: Python ≥ 3.10, COLMAP (a CUDA build is needed for dense reconstruction) and the packages in `requirements-lock.txt` (tested versions) or `requirements.txt` (minimum versions).

```bash
git clone https://github.com/udaka21/valve_rgb_poc.git
cd valve_rgb_poc
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
```

`config.yaml` calls `colmap` from the PATH; set `colmap.binary` to the full path if COLMAP is installed elsewhere. All paths in `config.yaml` are relative to the repository root.

Run the pipeline on the included R01 data, from the repository root:

```bash
python3 scripts/run_colmap.py       --config config.yaml --force --profile low_texture  # reconstruction
python3 scripts/align_to_robot.py   --config config.yaml   # metric scale and robot frame
python3 scripts/fuse_labels.py      --config config.yaml   # semantic label fusion
python3 scripts/estimate_axis.py    --config config.yaml   # axis estimation
python3 scripts/grasp_candidates.py --config config.yaml   # contact candidates
python3 scripts/evaluate.py         --config config.yaml   # metrics table
python3 scripts/experiments/cad_accuracy.py    --config config.yaml   # distances to the CAD model
python3 scripts/experiments/fusion_ablation.py --config config.yaml   # label-fusion ablation
python3 -m pytest -q tests                                  # synthetic unit tests
```

Each script exits with 0 (pass), 3 (pass with warnings; review the reported warnings) or 2 (failed check or invalid input). COLMAP is not deterministic, so a rerun can differ slightly from the saved results. The view-count experiments are run with `scripts/experiments/run_view_subsets.py` ([instructions](scripts/experiments/README.md)). Gaussian splatting needs a separate environment ([README_SPLAT.md](README_SPLAT.md)).

**Reproducibility.** The reconstruction and geometric evaluation pipeline can be reproduced using the supplied RGB images, segmentation masks, camera poses and reference data. Original data acquisition, segmentation inference and RGB-D reference generation require additional software and data, which are not included (see [PROCEDURE.md](PROCEDURE.md)).

## 6. Repository structure

```
config.yaml                  paths, labels, camera model and thresholds
scripts/                     pipeline stages (see Methodology)
scripts/vrp/                 library: configuration, I/O, geometry, fusion, axis, contacts
scripts/experiments/         validation experiments on R01
tests/                       synthetic unit tests
images/                      62 RGB images (R01)
static_masks/                2D masks (0 background, 1 body, 2 lever) and per-pixel probabilities
logs/manifest.json           intrinsics and the camera pose of every image in the robot base frame
calibration/valve_gt_R01.txt RGB-D reference pose (evaluation only)
models/TK-25A/               CAD meshes of the valve (.ply, metres) and dimension drawing (evaluation only)
results/                     R01 outputs: point clouds, labels, axis, contacts, metrics, figures
experiments/R01/             validation results: CSV, JSON, figures and report
docs/PIPELINE.md             detailed methodology
PROCEDURE.md                 acquisition and processing procedure for a new session
work/                        COLMAP working folder (generated, not included)
```

## 7. Limitations and future work

- Generalisation to other objects, other placements and other capture sessions has not yet been evaluated.
- The stem axis is a static geometric estimate; motion-based articulation estimation has not been implemented.
- Contact candidates have not been tested physically. Collision checking and inverse kinematics are not included, and the reported torque relationship (r·F per newton) is not a measured or safe torque.
- The reliability check can report `ok` for a wrong result (24-view subsets, fusion agreement 0.8, stem position errors above 20 mm). A check on lever completeness and on the stem position is future work.
- Some CAD dimensions are assumed rather than measured, so distances below about 1–2 mm cannot be separated from model error.
- Future work: the viewpoint-coverage experiment, more random draws per view count, view selection, and physical grasp trials.

## 8. Licence and contact

Code is released under the BSD 2-Clause licence ([LICENSE](LICENSE)). The pipeline uses COLMAP, OpenCV, NumPy, SciPy and Matplotlib, and optionally PyTorch and gsplat, each under its own licence. The 2D masks were produced by a separate segmentation pipeline that is not part of this repository. Parts of the code and documentation were developed with the assistance of an AI coding assistant (Claude, Anthropic).

Udaka A. Manawadu · udaka21@gmail.com · ORCID [0000-0003-0839-9944](https://orcid.org/0000-0003-0839-9944)
