# Reconstruction runs

NaturalTransRecon and RCTrans reconstructions of synthetic transparent objects under different camera selections. The analysis and findings are in `reconstruction.ipynb`.

## Folder layout

| Folder | Contents |
| --- | --- |
| `reconstruction.ipynb` | Analysis notebook: sections 1 to 6 cover the first 20 NaturalTransRecon runs, section 7 the follow-up NaturalTransRecon runs and section 8 the RCTrans runs |
| `scripts/` | NaturalTransRecon scripts: subset creation, the Slurm job script, scoring and figures, plus `ntr_changes.patch` |
| `confs/` | NaturalTransRecon configs with the shortened 50k / 20k / 50k schedule |
| `results/` | Scores as CSV files: `metrics.csv`, `stage_metrics.csv`, `mask_iou.csv`, `visual_hull.csv`, `win_loss.csv` and `followup_metrics.csv` |
| `figures/` | Figures of the Chamfer distances and the reconstructed dog and pig meshes |
| `rctrans/` | RCTrans subset script, Slurm job script, configs, scoring script and `rctrans_metrics.csv` |

## Reproducing the NaturalTransRecon runs

1. Clone [NaturalTransRecon](https://github.com/arkgao/NaturalTransRecon) and download its synthetic data.
2. Copy `confs/` and everything in `scripts/` into the NaturalTransRecon folder.
3. Inside the NaturalTransRecon folder, apply the patch with `git apply ntr_changes.patch`. It lets the training seed be set through the `NTR_SEED` environment variable; the `tseed1` runs use a second training seed this way, and every other run uses the default seed 0.
4. Make a subset with `python make_subsets.py <object> [photos] [selection seed]`, for example `python make_subsets.py dog 6 1`.
5. Run a case with `sbatch run_case.sh <case> 1`, for example `sbatch run_case.sh dog_uniform 1`.
6. Score the first 20 runs with `python surface_metrics.py` and `python chamfer.py`, and the follow-up runs with `python score_followups.py`.

## Reproducing the RCTrans runs

1. Clone [RCTrans](https://github.com/arkgao/RCTrans) and download its synthetic data and released results.
2. Copy `rctrans/confs/` into `RCTrans/TransRecon/confs/`, and `rctrans/make_rc_subsets.py` and `rctrans/run_rc.sh` into `RCTrans/TransRecon/`.
3. Inside `RCTrans/TransRecon`, make the subsets with `python make_rc_subsets.py`.
4. Run a case with `sbatch run_rc.sh <case> <config>`, using `optim_trans.conf` for the runs with refracted-direction supervision and `optim_trans_rayoff.conf` for the runs without it.
5. Score all runs with `python rctrans/score_rctrans.py` from inside `RCTrans/TransRecon`.