# work/

COLMAP's working folder. It is empty in the repository on purpose: `scripts/run_colmap.py` fills it
when you run the pipeline (feature database, sparse and dense models, depth maps; about 650 MB for
the 62 R01 images), and `align_to_robot.py` writes `alignment.json` here.

Everything in it is regenerated, so it is not published. The outputs used in the README are in
`results/` and `experiments/R01/`.
