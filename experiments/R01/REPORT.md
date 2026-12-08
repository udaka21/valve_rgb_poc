# R01 validation experiments

All experiments reuse the existing R01 session: 62 RGB images, the arm's camera poses, the saved 2D masks, the TK-25A CAD model and the RGB-D reference (`valve_gt_R01.txt`). No new data was captured and the robot was not moved. The original R01 outputs in `results/`, `work/` and `logs/` were not changed; every experiment writes to its own folder under `experiments/R01/`.

Three kinds of quality are kept apart throughout:

- **Geometric accuracy:** axis errors and cloud-to-CAD distances.
- **Rendering quality:** splat PSNR and SSIM.
- **Manipulation reliability:** not measured. No grasp was executed. "Contacts kept" counts geometric candidates only.

**Angle conventions.** The stem direction error is the angle between the estimated and reference stem vectors, both directed from body to lever (0° to 180°); a value above 90° means the estimated axis points the wrong way. The flow axis error is the angle between undirected lines (0° to 90°). "Stem line" is the perpendicular distance from the reference ball centre to the estimated stem line.

**About the reference.** Every "error" below is disagreement with the RGB-D reference, which is itself an estimate: the CAD model fitted to depth, with a stated sigma of 4.3 mm and 1.0 deg. Errors smaller than that sigma cannot be resolved. Experiment 4 shows that the reference pose itself moves by several degrees when refined.

**About choosing settings.** The default fusion setting (min_views 3, agreement 0.70) was fixed before R01 was run. The ablation shows sensitivity; it is not used to pick a new default, because picking on the evaluation data would bias the result.

## Status

| Experiment | Status |
|---|---|
| 1 View count (8 to 62 images) | **Done for 24, 32 and 48** (3 random draws each) and for 8 and 16 (seed 0 only), with COLMAP poses; 8, 16 and 24 (seed 0) also with arm poses. Seeds 1 and 2 of 8 and 16 not run |
| 2 Viewpoint coverage (narrow / medium / wide, 16 images) | Subsets frozen; **not run yet** |
| 3 Label-fusion ablation | Done (this report) |
| 4 Reconstruction accuracy against CAD | Done (this report) |
| 5 Splat rendering quality (optional) | PSNR and SSIM done; LPIPS not computed (package not installed; never downloaded here) |

## Experiment 1: view count

Run with `run_view_subsets.py` on three random draws (seeds 0, 1, 2) of 24, 32 and 48 images and on seed 0 of 8 and 16 images, in two modes. Raw results: `view_subsets/runs.csv` (COLMAP poses) and `view_subsets/runs_arm.csv` (arm poses). All other settings were R01's (COLMAP 4.2.1 with CUDA, `low_texture` profile, dense MVS, fusion min_views 3 and agreement 0.70). The full 62-image run is the main R01 result (`results/metrics.md`).

**COLMAP poses** (structure-from-motion decides the camera poses, then alignment to the arm), every run:

| images | draw | registered | axis check | stem dir error (deg) | flow axis error (deg) | stem line vs ref. origin (mm) | lever length error (mm) | CAD median body / lever (mm) | patch-match (s) |
|---|---|---|---|---|---|---|---|---|---|
| 8 | s0 | 3 | not run (too few points) | – | – | – | – | – | 14 |
| 16 | s0 | 8 | not run (too few points) | – | – | – | – | – | 48 |
| 24 | s0 | 12 | **ok** | **126.4**\* | 14.0 | 8.4 | −89.8 | – | 80 |
| 24 | s1 | 21 | weak (body radius unstable) | 6.1 | 29.3 | 5.8 | −3.6 | 1.51 / 1.26 | 151 |
| 24 | s2 | 14 | ok | 7.0 | 5.9 | 14.6 | −4.8 | 4.01 / 0.73 | 97 |
| 32 | s0 | 32 | ok | 5.7 | 4.1 | 10.6 | −0.5 | 1.95 / 2.41 | 250 |
| 32 | s1 | 29 | ok | 6.8 | 5.7 | 21.8 | +2.5 | 1.24 / 1.13 | 217 |
| 32 | s2 | 21 | ok | 10.1 | 9.1 | 23.6 | −0.7 | 1.84 / 1.30 | 163 |
| 48 | s0 | 48 | ok | 5.3 | 10.4 | 25.6 | +1.2 | 1.67 / 2.71 | 380 |
| 48 | s1 | 48 | ok | 5.5 | 4.2 | 8.3 | +2.9 | 1.72 / 1.72 | 379 |
| 48 | s2 | 47 | ok | 4.4 | 14.2 | 24.5 | +2.8 | 1.50 / 2.61 | 371 |
| 62 | all | 62 | ok | 5.3 | 4.2 | 8.5 | +2.4 | 1.54 / 2.00 | 544 |

\* 126.4° between the directed stem vectors, which corresponds to 53.6° between the undirected axis lines.

Summary by number of images (3 draws each):

| images | stem direction recovered (< 15°) | stem dir error range (deg) | stem line vs ref. origin range (mm) | silent failures (check `ok`, axis wrong) |
|---|---|---|---|---|
| 24 | 2 of 3 | 6.1–7.0 (plus one at 126.4) | 5.8–14.6 | 1 of 3 |
| 32 | 3 of 3 | 5.7–10.1 | 10.6–23.6 | 0 of 3 |
| 48 | 3 of 3 | 4.4–5.5 | 8.3–25.6 | 0 of 3 |
| 62 | 1 run | 5.3 | 8.5 | – |

**Arm poses** (`triangulate_known_poses.py`: the recorded arm poses are used directly, then triangulation and dense MVS):

| images | images posed | dense points | body / lever points | axis check | stem dir error (deg) | lever length error (mm) |
|---|---|---|---|---|---|---|
| 8 | 8 | 1,471 | 0 / 0 | not run | – | – |
| 16 | 16 | 3,394 | 3 / 7 | not run | – | – |
| 24 | 24 | 15,245 | 152 / 167 | **ok** | **123.5** (56.5 undirected) | −81.8 |

**What this shows.**

- **8 and 16 random views are too few:** too little of the valve is reconstructed and labelled for an axis to be fitted, and the pipeline stops and says so.
- **24 views are unreliable.** In one draw of three the axis check said `ok` while the stem direction was wrong by 126° (54° as an undirected line) and the lever was reconstructed 90 mm short: a **silent failure**, because the lever was only partly observed and the checks do not test lever completeness. Using the arm's poses instead of COLMAP's gave the same failure (123.5°), so the limit is how much of the thin lever is seen, not pose estimation. The other two draws recovered the stem direction (6–7°); one of them was correctly flagged `weak` because its body radius was unstable.
- **In the tested subsets, 32 views recovered the stem direction in every draw** (3 of 3 at 32, 3 of 3 at 48), within 10.1° at 32 and 5.5° at 48, against 5.3° with all 62. The lever length stays within 3 mm of the catalogue value and the median distance to the CAD surface within about 1 to 2.7 mm. Dense MVS takes 163–250 s at 32 views against 544 s at 62.
- **The stem position is the weak part.** Even with 32 or 48 views the stem line passes 8 to 26 mm from the reference origin (8.5 mm with all 62), and adding views does not reliably reduce it. In four runs it was more than 20 mm off while the check said `ok`. The stem *direction* is robust from 32 views; its *position* along the body is not, and needs a dedicated check.
- Registration varies between draws (21 to 32 of 32 images registered), and COLMAP is not deterministic, so the same subset can give a different result on a rerun.
- CAD accuracy was not computed for 8, 16 and 24 s0 (those runs stopped before that step).
- In the tested R01 subsets, 32 views recovered the stem direction, whereas 24 views produced an unreliable estimate. Further trials are required to establish a reliable minimum view count.

## Subset design (experiments 1 and 2)

The subsets were drawn once, with fixed seeds, from the arm's camera positions only; no image content was used. They are listed in `view_subsets/subsets.json`.

- **View count:** 8, 16, 24, 32 and 48 images (3 random draws each), plus all 62.
- **Coverage at 16 images:**
  - narrow = 16 consecutive cameras in azimuth;
  - medium = 16 spread over 32 consecutive cameras;
  - wide = 16 spread over all cameras.
- Each class is run at 3 positions or seeds. "Narrow" is narrow in azimuth only: these subsets still span 80 to 88 deg of elevation.

| subset | images | azimuth span (deg) | elevation span (deg) |
|---|---|---|---|
| count08_s0 | 8 | 137 | 75 |
| count08_s1 | 8 | 154 | 83 |
| count08_s2 | 8 | 139 | 83 |
| count16_s0 | 16 | 150 | 74 |
| count16_s1 | 16 | 164 | 87 |
| count16_s2 | 16 | 159 | 85 |
| count24_s0 | 24 | 164 | 88 |
| count24_s1 | 24 | 167 | 87 |
| count24_s2 | 24 | 164 | 88 |
| count32_s0 | 32 | 166 | 89 |
| count32_s1 | 32 | 163 | 88 |
| count32_s2 | 32 | 167 | 90 |
| count48_s0 | 48 | 166 | 90 |
| count48_s1 | 48 | 167 | 90 |
| count48_s2 | 48 | 167 | 88 |
| count62_all | 62 | 167 | 90 |
| arc_narrow_start | 16 | 28 | 86 |
| arc_narrow_middle | 16 | 54 | 88 |
| arc_narrow_end | 16 | 38 | 80 |
| arc_medium_start | 16 | 98 | 88 |
| arc_medium_middle | 16 | 99 | 90 |
| arc_medium_end | 16 | 97 | 90 |
| arc_wide_s0 | 16 | 165 | 90 |
| arc_wide_s1 | 16 | 157 | 88 |
| arc_wide_s2 | 16 | 163 | 90 |

`run_view_subsets.py` reruns the whole pipeline on each subset with R01's recorded settings: COLMAP 4.2.1 with CUDA, the `low_texture` profile, dense MVS, alignment to the arm, fusion, axis, contacts and CAD accuracy. Each subset runs in its own folder under `runs/exp_views/`, failures are recorded, and the results are collected in `view_subsets/runs.csv`. `summarise_view_subsets.py` then writes the summary tables and figures. Expected time: about 2 to 2.5 hours, dominated by patch-match (R01 took 544 s for 62 images).

## Experiment 3: label-fusion ablation

**Method.**

- The per-point, probability-weighted votes saved by semantic label fusion (`results/fusion_votes.npz`, 249,023 dense points) were re-decided for min_views in {1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40} and agreement in {0.5, 0.6, 0.7, 0.8, 0.9}.
- The reconstruction, visibility test, masks, axis parameters and contact parameters were unchanged, and the unchanged axis-estimation and contact-candidate code was rerun on each setting.
- As a check, the default setting reproduced the saved labels exactly and the original axis result (stem 5.28 deg, stem line 8.49 mm).

![Label-fusion ablation](fusion_ablation/fusion_ablation.png)

The figure shows labelled points (a) and the stem line error against the reference (b, c) as each threshold changes. Filled markers: the pipeline's own check said `ok`; open markers: `weak`. The dashed line marks the default.

**Agreement threshold** (min_views 3):

| agreement | body pts | lever pts | unknown | axis check | stem dir (deg) | flow (deg) | stem line (mm) | lever length err (mm) | body diameter err (mm) | contacts kept |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 7803 | 3478 | 347 | ok | 6.1 | 4.8 | 5.1 | 1.2 | -1.5 | 6 |
| 0.6 | 5058 | 3258 | 5104 | ok | 5.9 | 4.5 | 5.7 | 1.4 | -1.6 | 7 |
| 0.7 | 2041 | 2957 | 9920 | ok | 5.3 | 4.2 | 8.5 | 2.4 | -0.8 | 8 |
| 0.8 | 438 | 1996 | 13474 | ok | 4.6 | 17.2 | 30.9 | -0.9 | -5.6 | 2 |
| 0.9 | 33 | 845 | 16841 | weak | 6.8 | 68.9 | 32.8 | -5.1 | -13.0 | 1 |

**Minimum observing views** (agreement 0.70):

| min_views | body pts | lever pts | axis check | stem dir (deg) | stem line (mm) | contacts kept |
|---|---|---|---|---|---|---|
| 1 | 2041 | 2957 | ok | 5.3 | 8.5 | 8 |
| 2 | 2041 | 2957 | ok | 5.3 | 8.5 | 8 |
| 3 | 2041 | 2957 | ok | 5.3 | 8.5 | 8 |
| 5 | 2041 | 2957 | ok | 5.3 | 8.5 | 8 |
| 8 | 2041 | 2957 | ok | 5.3 | 8.5 | 8 |
| 12 | 2019 | 2956 | ok | 5.2 | 8.8 | 8 |
| 16 | 1947 | 2954 | ok | 5.2 | 9.1 | 8 |
| 20 | 1857 | 2953 | ok | 5.2 | 23.5 | 8 |
| 25 | 1679 | 2950 | ok | 5.3 | 23.9 | 8 |
| 30 | 1484 | 2948 | ok | 5.2 | 24.8 | 8 |
| 40 | 1238 | 2883 | ok | 5.5 | 27.6 | 8 |

**Findings.**

- **Minimum views barely matters at 62 views.** The points on and near the valve are seen by many views: 5th, 50th and 95th percentiles of 20, 44 and 57. So min_views up to 16 changes almost nothing. From 20 upward it removes body points unevenly, and the stem line error jumps from about 9 mm to over 23 mm. The parameter will matter in the view-count experiment, where the views are few.
- **Agreement is the sensitive parameter.**
  - Lowering it (0.5 to 0.6) labels more body points and gives a slightly smaller stem line error, but fewer contacts are kept: 6 to 7 of 8.
  - Raising it to 0.8 leaves too few body points: the flow axis error rises to 17.2 deg and the stem line error to 30.9 mm.
- **Silent failure: the pipeline's checks did not flag it.** At agreement 0.8, and at min_views 20 or more, the axis status stayed `ok` while the stem line was more than 20 mm off. Only at 0.9 did the check report `weak` (too few body-cylinder inliers). The current checks catch missing data, not a biased body fit. A check on body point count or symmetry along the flow axis is needed; it was not added here, so that nothing is tuned on R01.
- **Stem direction is robust.** It stays between 4.6 and 6.8 deg in every setting, because it comes from the lever plane, and the lever is labelled well everywhere.

## Experiment 4: reconstruction accuracy against the CAD model

**Method.**

- The TK-25A body and lever meshes (lever rotated to the reference handle angle, -80.81 deg) were sampled at 0.5 mm and placed at the RGB-D reference pose.
- For each RGB-only point labelled body or lever, the distance to the nearest CAD surface of that part was measured, in the robot base frame. The RGB-only scale comes from the arm's camera poses, never from valve size.
- **Completeness:** the share of the CAD outer surface (bore and threads excluded) with a reconstructed point within 2 or 5 mm.
- **Condition A:** the CAD at the reference pose.
- **Condition B:** the CAD rigidly refined onto the RGB points by trimmed ICP, with its shape kept fixed.
- **Handle-angle sign.** The reference file does not state its convention, so both signs were tested on the lever points. The median distance was 2.0 mm with one sign and 33.8 mm with the other; the first was used.

![Accuracy against CAD](cad_accuracy/cad_accuracy.png)

The figure shows (a) the cumulative share of points within each distance of the CAD surface and (b) the distances at the reference pose, drawn on the points and viewed along the reference stem axis. No point lies beyond 10 mm.

| condition | part | points | median (mm) | RMS (mm) | p90 (mm) | within 2 mm | within 5 mm | completeness 2 mm | completeness 5 mm |
|---|---|---|---|---|---|---|---|---|---|
| A reference pose | body | 2041 | 1.54 | 2.24 | 3.42 | 65% | 97% | 29% | 67% |
| A reference pose | lever | 2957 | 2.00 | 2.76 | 4.47 | 50% | 94% | 18% | 54% |
| B after rigid ICP | body | 2041 | 2.03 | 3.33 | 5.84 | 49% | 85% | 32% | 68% |
| B after rigid ICP | lever | 2957 | 0.66 | 1.48 | 1.80 | 90% | 98% | 43% | 74% |

**Findings.**

- **Accuracy.** At the reference pose, half of the body points lie within 1.5 mm of the CAD and half of the lever points within 2.0 mm. 90 % lie within 3.4 mm (body) and 4.5 mm (lever). This is millimetre-level agreement from RGB images scaled only by the arm.
- **Completeness is partial.** At 5 mm it is 67% for the body and 54% for the lever. The capture covers a 167 deg arc, so the far side and the underside are not seen. That is expected and is part of the coverage question in Experiment 2.
- **The reference pose itself moves.** When the CAD is refined onto the RGB points (B), it moves 7.7 mm and 7.6 deg, and its stem axis changes by 5.4 deg.
  - The lever then fits much better (median 0.66 mm) but the body fits worse (median 2.03 mm).
  - So no single rigid pose of this CAD fits both parts. That points to CAD dimensions assumed rather than measured (grip rise, plate thickness, centre body diameter) or to the lever angle.
  - The ICP-refined stem axis is 4.1 deg from the RGB-only stem axis, against 5.3 deg for the reference. Part of the 5 deg stem disagreement may be the reference, but this is not proven: the refinement uses the RGB points themselves.

## Experiment 5 (optional): splat rendering quality

**Method.** PSNR and SSIM (scikit-image) were computed on the 8 held-out views saved by `gaussian_splat.py`, comparing each render (left half) with the real photo (right half), which training never saw. PSNR from these 8-bit PNGs (mean 24.81 dB) matches the training log's float value (24.80 dB).

| view | PSNR (dB) | SSIM |
|---|---|---|
| 000001 | 19.74 | 0.852 |
| 000009 | 23.46 | 0.914 |
| 000017 | 25.36 | 0.883 |
| 000025 | 23.89 | 0.892 |
| 000033 | 23.85 | 0.909 |
| 000041 | 27.71 | 0.915 |
| 000049 | 29.48 | 0.942 |
| 000057 | 24.97 | 0.878 |
| **mean** | **24.81** | **0.898** |

**LPIPS** was not computed: the `lpips` package is not installed, and its network weights would need a download. The optional installation is described in `scripts/experiments/README.md`.

These figures are rendering quality only and say nothing about geometric accuracy. The weakest view (000001, 19.7 dB) contains pink foam that moves with the camera, which breaks the splat's static-scene assumption.

## Limitations

- **One session (R01).** All results describe one valve placement and one capture; generalisation to other objects has not yet been evaluated. There is no estimate of run-to-run variation beyond the subset draws.
- **The reference is not ground truth.** It is an RGB-D CAD fit, with stated sigma and a pose that moves when refined.
- **Some CAD dimensions are assumed rather than measured.** Distances below about 1 to 2 mm cannot be separated from model error.
- **Contacts are geometric candidates only.** IK and collisions are unchecked, nothing was executed, and there is no physical grasp validation.
- **No motion-based articulation estimate.** The stem axis is a static geometric hypothesis.
