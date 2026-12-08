# R01 validation experiments

These experiments use only the existing R01 session. They capture no data, move no robot, and never write to `results/`, `work/` or `logs/`. Every output goes under `experiments/R01/`, or under `runs/exp_views/` for the per-subset pipeline runs. Findings are reported in `experiments/R01/REPORT.md`.

`summarise_view_subsets.py` additionally needs `pandas`, and `splat_metrics.py` needs `scikit-image`; neither is in `requirements-lock.txt`.

| # | Script | Where it runs | Time |
|---|---|---|---|
| 1, 2 | `make_view_subsets.py` (already run; subsets frozen in `experiments/R01/view_subsets/subsets.json`) | anywhere | seconds |
| 1, 2 | `run_view_subsets.py`, then `summarise_view_subsets.py` | a machine with COLMAP built with CUDA | about 2 to 2.5 h for all subsets |
| 3 | `fusion_ablation.py` | anywhere | about 30 s |
| 4 | `cad_accuracy.py` | anywhere | seconds |
| 5 | `splat_metrics.py` | anywhere | seconds |

## Running experiments 1 and 2 (from the repository root, in the project's virtual environment)

```bash
python scripts/experiments/run_view_subsets.py --dry-run         # list the 25 runs
python scripts/experiments/run_view_subsets.py --only count08_s0  # one quick test run first (~2 min)
python scripts/experiments/run_view_subsets.py                    # all remaining runs (seed 0 of every condition first)
python scripts/experiments/summarise_view_subsets.py              # tables + figures from runs.csv
```

- **Stopping and resuming.** You can stop with Ctrl+C at any point. Rerunning continues with the subsets that are not yet in `experiments/R01/view_subsets/runs.csv`.
- **Failed subsets** are kept in the table with the step that failed: `exit_colmap`, `exit_align` and so on. Look at `runs/exp_views/<id>/logs/step_*.log`.
- **Same settings as R01.** Every subset uses COLMAP with the `low_texture` profile, which the recorded R01 run used, plus the R01 config's fusion, axis and contact parameters.

## Optional: LPIPS for experiment 5

LPIPS needs the `lpips` package and AlexNet weights, which download on first use (a few hundred MB, including torchvision). Optional installation:

```bash
.venv-splat/bin/pip install lpips
.venv-splat/bin/python scripts/experiments/splat_metrics.py
```
