# valve_rgb_poc

**RGB-only multi-view reconstruction of an articulated object (a lever ball valve), with 3D part labels, a stem-axis estimate and geometric contact candidates for a robot arm.**

A small proof of concept by Udaka A. Manawadu. It is a rigid articulated test object, not a cable loom, and it is not a finished manipulation system: see [Limitations](#limitations).

![Pipeline stages on the R01 session](experiments/R01/pipeline_figure/pipeline_stages.png)

## What it does

A JACO arm carries a RealSense camera around a KITZ TK-25A ball valve and records 62 colour images (session **R01**). The pipeline then:

1. **Reconstructs** the scene from the RGB images only with COLMAP (structure-from-motion + multi-view stereo). The RealSense depth is never used to build the model.
2. **Sets metric scale and the robot frame** from the arm's recorded camera poses (Sim(3) fit; no valve dimension is used).
3. **Fuses 2D part masks into 3D** (body / lever) by probability-weighted multi-view voting with a visibility test.
4. **Estimates the stem axis**: lever-blade plane for the stem direction, body cylinder for the flow axis.
5. **Proposes contact candidates** along the lever (geometry only: lever arm, turning direction, clearance, support).
6. **Checks reliability** at every stage and reports `ok` or `weak` with the reason.

A depth-based RGB-D estimate and the CAD model are used **only as separate references** for evaluation.

## Results on R01 (62 images)

| | Result |
|---|---|
| Images registered by COLMAP | 62 / 62, reprojection error 0.95 px |
| Camera position residual (SfM vs arm) | median 2.8 mm |
| Stem direction vs RGB-D reference | 5.3° |
| Stem line vs reference origin | 8.5 mm |
| Lever length / body diameter error vs catalogue / caliper | +2.4 mm / −0.8 mm |
| Cloud-to-CAD distance at the reference pose (median) | body 1.54 mm, lever 2.00 mm |
| Contact candidates | 8 proposed, 8 kept (geometry only, no grasp executed) |

The reference is itself an estimate (stated σ ≈ 4.3 mm, 1.0°), so errors below that level cannot be resolved.

![Stem axis estimate](results/gate4_axis.png)

## Validation experiments (existing R01 data only)

No new data was captured and the robot was not moved. Details: [experiments/R01/REPORT.md](experiments/R01/REPORT.md).

- **Label-fusion ablation.** Minimum observing views has minimal effect up to 16 (stem line error 8.5–9.1 mm); from 20 upwards it rises to 23–28 mm. Agreement 0.8 gives a 30.9 mm stem-line error while the check still says `ok`, which is a silent failure; only 0.9 is flagged `weak`.
- **Accuracy against CAD.** Median distance 1.54 mm (body) and 2.00 mm (lever) at the reference pose; completeness within 5 mm is 67 % (body) and 54 % (lever).
- **Number of views** (3 random draws each for 24, 32 and 48). With 8 or 16 images too little of the valve is reconstructed and no axis is produced. With 24 images one draw in three failed silently: the check said `ok` but the stem axis was 126° wrong because the lever was only partly reconstructed (the arm's poses gave the same failure). **From 32 images the stem direction was recovered in every draw** (5.7–10.1° at 32, 4.4–5.5° at 48, 5.3° at 62), with dense MVS taking 163–250 s instead of 544 s. The stem *position* is less robust: with 32 or 48 images it was 8–26 mm from the reference, and in four runs more than 20 mm off while the check still said `ok`.
- **Gaussian splatting** (rendering only, not used for any measurement): PSNR 24.8 dB, SSIM 0.90 on 8 test renders.

![Label-fusion ablation](experiments/R01/fusion_ablation/fusion_ablation.png)

## Limitations

- One object, one session (R01). No claims about other valves, other objects or cable looms.
- The axis is a **geometric hypothesis**, not motion-based articulation estimation.
- **No grasp or turning was executed.** Contacts are geometric candidates; collision and IK are unchecked; torque values are ideal r·F per newton, not safe or measured torques.
- The reliability check can pass a wrong answer (fusion agreement 0.8; 24 views). A stricter check is future work.
- The full scan uses 62 views and dense MVS takes about 9 minutes on the GPU used (see Tested environment). 32 random views recovered the stem direction in 3 of 3 draws, but the stem position needs a better check before fewer views can be called reliable.
- Thresholds in `config.yaml` are proposed starting values, not validated ones.

## Data in this repository

| Path | Content |
|---|---|
| `images/` | 62 raw RGB images, 640×480 (R01) |
| `static_masks/` | 2D masks (0 background, 1 body, 2 lever) and per-pixel probabilities, from the existing segmentation (YOLOv8s + RASE-UNet) |
| `logs/manifest.json` | colour intrinsics and the camera pose of every image in the robot base frame |
| `results/` | R01 outputs: point clouds, labels, axis, contacts, metrics, figures |
| `experiments/R01/` | validation experiments: CSV, JSON, figures and report |
| `models/TK-25A/` | CAD model of the valve: body, lever and full meshes (`.ply`, metres; valve frame: origin at the ball centre, x = flow axis, z = stem axis) and the dimension drawing (`TK-25A_dimensions.png`) |
| `calibration/valve_gt_R01.txt` | the RGB-D reference: the CAD model fitted to the depth clouds of the R01 captures (valve pose in the robot base frame, handle angle, stated σ 4.3 mm / 1.0°) |

Not included: the capture software and segmentation models (`Valve_Pipeline`), and the raw depth data the reference was fitted to.

**What can be reproduced from this repository alone.** Everything in the README: the reconstruction, alignment, label fusion, axis estimate, contact candidates, the internal checks, and the reference-based validation (errors against the RGB-D reference, cloud-to-CAD distances, fusion ablation). The one step that cannot be redone here is the RGB-D reference fit itself, which needs the depth data and `Valve_Pipeline`; its result is provided as `calibration/valve_gt_R01.txt`. Some CAD dimensions are assumed rather than measured, so distances below about 1 to 2 mm cannot be separated from model error.

## Running it

Requirements: Python ≥ 3.10, COLMAP (a CUDA build is needed for dense reconstruction), and the packages in `requirements.txt` (minimum versions) or `requirements-lock.txt` (the exact tested versions).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
```

`config.yaml` calls `colmap` from your PATH; set `colmap.binary` to the full path if yours is elsewhere. Then, from this folder, with the included images, masks and poses:

```bash
python3 scripts/run_colmap.py      --config config.yaml --force --profile low_texture   # Gate 2: SfM + MVS
python3 scripts/align_to_robot.py  --config config.yaml   # metric scale and robot frame from arm poses
python3 scripts/fuse_labels.py     --config config.yaml   # Gate 3: 3D labels
python3 scripts/estimate_axis.py   --config config.yaml   # Gate 4: stem axis
python3 scripts/grasp_candidates.py --config config.yaml  # Gate 5: contact candidates
python3 scripts/evaluate.py        --config config.yaml   # metrics table
python3 scripts/experiments/cad_accuracy.py   --config config.yaml   # cloud-to-CAD distances
python3 scripts/experiments/fusion_ablation.py --config config.yaml  # label-fusion ablation
python3 -m pytest -q tests                                 # synthetic tests
```

COLMAP is not deterministic, so a rerun can differ slightly from the saved results. Capturing new sessions (`import_captures.py`, `capture_monitor.py`) needs the separate `Valve_Pipeline` software; see [PROCEDURE.md](PROCEDURE.md). Optional Gaussian splatting: [README_SPLAT.md](README_SPLAT.md). Experiment scripts: [scripts/experiments/README.md](scripts/experiments/README.md). Stage-by-stage design notes: [docs/PIPELINE.md](docs/PIPELINE.md).

Exit codes: 0 pass, 3 pass with warnings (read them), 2 failed check or bad input.

## Tested environment

The R01 results were produced with:

| | Version |
|---|---|
| OS | Ubuntu 24.04.5 LTS |
| GPU / driver | NVIDIA GeForce RTX 5080, 16 GB / driver 595.58.03 |
| CUDA toolkit | 12.8 |
| COLMAP | 4.2.1, built from source with CUDA |
| Python | 3.12.3 |
| Python packages | `requirements-lock.txt` (numpy 2.5.5, scipy 1.18.1, opencv-python 5.1.0.95, pyyaml 6.0.4, matplotlib 3.11.2, pytest 9.2.0) |
| Optional splatting | `requirements-splat-lock.txt` (torch 2.11.0+cu128, gsplat 1.5.3) |

Dense MVS on 62 images took about 9 minutes on this GPU.

## Repository layout

```
config.yaml                 paths, labels, camera model, thresholds
scripts/run_colmap.py       Gate 2: COLMAP SfM and dense MVS
scripts/align_to_robot.py   Gate 2: Sim(3) to the robot base frame
scripts/fuse_labels.py      Gate 3: multi-view label fusion
scripts/estimate_axis.py    Gate 4: stem and flow axes
scripts/grasp_candidates.py Gate 5: contact candidates
scripts/evaluate.py         metrics
scripts/triangulate_known_poses.py   alternative: reconstruction from the arm poses
scripts/gaussian_splat.py   optional renders (rendering only)
scripts/experiments/        validation experiments on R01
scripts/vrp/                library: config, io, geometry, fusion, axis, contacts
models/TK-25A/              CAD model of the valve (reference only)
calibration/valve_gt_R01.txt RGB-D reference pose (reference only)
tests/                      synthetic tests
```

## Safety

The code never commands the robot. Images were captured with separate software under operator supervision, with the valve isolated, depressurised and fixed.

## License

BSD 2-Clause. See [LICENSE](LICENSE).

## Contact

Udaka A. Manawadu · udaka21@gmail.com · ORCID [0000-0003-0839-9944](https://orcid.org/0000-0003-0839-9944)
