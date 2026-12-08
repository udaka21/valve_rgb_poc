# R01 validation experiments (no new data, no robot motion)

All experiments reuse the existing R01 session: 62 RGB images, the arm's camera poses, the saved 2D masks, the TK-25A CAD model and the RGB-D reference (`valve_gt_R01.txt`). No new data was captured and the robot was not moved. The original R01 outputs in `results/`, `work/` and `logs/` were not changed; every experiment writes to its own folder under `experiments/R01/`.

Three kinds of quality are kept apart throughout:

- **Geometric accuracy:** axis errors and cloud-to-CAD distances.
- **Rendering quality:** splat PSNR and SSIM.
- **Manipulation reliability:** not measured. No grasp was executed. "Contacts kept" counts geometric candidates only.

**About the reference.** Every "error" below is disagreement with the RGB-D reference, which is itself an estimate: the CAD model fitted to depth, with a stated sigma of 4.3 mm and 1.0 deg. Errors smaller than that sigma cannot be resolved. Experiment 4 shows that the reference pose itself moves by several degrees when refined.

**About choosing settings.** The default fusion setting (min_views 3, agreement 0.70) was fixed before R01 was run. The ablation shows sensitivity; it is not used to pick a new default, because picking on the evaluation data would bias the result.

## Status

| Experiment | Status |
|---|---|
| 1 View count (8 to 62 images) | Subsets frozen; **to be run on the CUDA machine** (`run_view_subsets.py`) |
| 2 Viewpoint coverage (narrow / medium / wide, 16 images) | Subsets frozen; **to be run on the CUDA machine** |
| 3 Label-fusion ablation | Done (this report) |
| 4 Reconstruction accuracy against CAD | Done (this report) |
| 5 Splat rendering quality (optional) | PSNR and SSIM done; LPIPS not computed (package not installed; never downloaded here) |

## Experiment 3: label-fusion ablation

**Method.**

- The per-point, probability-weighted votes saved by Gate 3 (`results/fusion_votes.npz`, 249,023 dense points) were re-decided for min_views in {1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40} and agreement in {0.5, 0.6, 0.7, 0.8, 0.9}.
- The reconstruction, visibility test, masks, axis parameters and contact parameters were unchanged, and the frozen Gate 4 and Gate 5 code was rerun on each setting.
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
  - So no single rigid pose of this CAD fits both parts. That points to CAD dimensions marked ASSUMED (grip rise, plate thickness, centre body diameter) or to the lever angle.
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

**LPIPS** was not computed: the `lpips` package is not installed, and its network weights would need a download. The command to add it, if wanted, is in `README.md`.

These figures are rendering quality only and say nothing about geometric accuracy. The weakest view (000001, 19.7 dB) contains pink foam that moves with the camera, which breaks the splat's static-scene assumption.

## Experiments 1 and 2: frozen subsets (to be run)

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

## Limitations

- **One session (R01).** All results describe one valve placement and one capture. There is no estimate of run-to-run variation beyond the subset draws.
- **The reference is not ground truth.** It is an RGB-D CAD fit, with stated sigma and a pose that moves when refined.
- **The CAD model contains ASSUMED dimensions.** Distances below about 1 to 2 mm cannot be separated from model error.
- **Contacts are geometric candidates only.** IK and collisions are unchecked, nothing was executed, and there is no physical grasp validation.
- **No motion-based articulation estimate.** The stem axis is a static geometric hypothesis.
