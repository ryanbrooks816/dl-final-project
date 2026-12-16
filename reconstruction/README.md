# Reconstruction runs

NaturalTransRecon and RCTrans reconstructions of synthetic transparent objects under different camera selections, for the CSCI 2470 final project "Viewpoint Selection for 3D Reconstruction of Transparent Objects". The full team repository is [ryanbrooks816/dl-final-project](https://github.com/ryanbrooks816/dl-final-project); this folder is its `reconstruction/` folder. The notebook refers to a few files that live elsewhere in the team repository (`src/main.ipynb`, `src/reconstruction.ipynb` and `experiments/`).

The analysis and findings are in `reconstruction.ipynb`.

## Folder layout

| Folder | Contents |
| --- | --- |
| `reconstruction.ipynb` | Analysis notebook: sections 1 to 6 cover the first 20 NaturalTransRecon runs, section 7 the follow-up NaturalTransRecon runs and section 8 the RCTrans runs |
| `scripts/` | NaturalTransRecon scripts: subset creation, the Slurm job script, scoring and figures, plus `ntr_changes.patch` |
| `confs/` | NaturalTransRecon configs with the shortened 50k / 20k / 50k schedule |
| `results/` | Scores as CSV files: `metrics.csv`, `stage_metrics.csv`, `mask_iou.csv`, `visual_hull.csv`, `win_loss.csv`, `followup_metrics.csv` and `chamfer_results.txt` |
| `figures/` | Figures of the Chamfer distances and the reconstructed dog and pig meshes |
| `rctrans/` | RCTrans subset script (with its helper `team_views.py`), Slurm job script, configs, scoring script and `rctrans_metrics.csv` |

## Environment

All runs were made on Brown's Oscar cluster, one NVIDIA L40S per job.

- NaturalTransRecon: conda environment `csci2470` (Python 3.10, torch 2.0.1+cu118, torchvision 0.15.2+cu118, numpy 1.26.4, kaolin 0.14.0, plus NaturalTransRecon's requirements).
- RCTrans: conda environment `rctrans`, set up from RCTrans's own instructions.

The job scripts activate these environments by name. If your environments have other names, change the `conda activate` line in `scripts/run_case.sh` and `rctrans/run_rc.sh`. The job scripts run in the folder they are submitted from and write their logs to `logs/`, so create that folder first with `mkdir -p logs`.

## Reproducing the NaturalTransRecon runs

### Setup

1. Clone [NaturalTransRecon](https://github.com/arkgao/NaturalTransRecon) and download its synthetic data (cloud, dog, monkey, pig). Each object must be reachable as `data/<object>` inside the NaturalTransRecon folder, for example with `ln -s <download folder>/syn/dog data/dog`.
2. Copy `confs/` and everything in `scripts/` into the NaturalTransRecon folder, replacing the original configs and `export_mask.py`.
3. Inside the NaturalTransRecon folder, apply the patch with `git apply ntr_changes.patch`. Together with the copied `export_mask.py`, it lets every pipeline step read its training seed from the `NTR_SEED` environment variable; without the variable the seed stays 0, as in the original code.

All commands below run inside the NaturalTransRecon folder. `run_case.sh <case> <first step>` runs the pipeline steps from `<first step>` on: 1 scene learning, 2 mask export, 3 texture export, 4 initial shape, then refractive optimization.

### First 20 runs (sections 2 to 6)

```bash
for o in cloud dog monkey pig; do python make_subsets.py $o; done
for o in cloud dog monkey pig; do sbatch -J $o run_case.sh $o 1; done
for o in cloud dog monkey pig; do for s in uniform elevation random clustered; do sbatch -J ${o}_$s run_case.sh ${o}_$s 1; done; done
```

`make_subsets.py <object> [photos] [selection seed]` writes one subset per rule to `data/<object>_<rule>`, holding out the same 4 views for every rule. The photo count defaults to 10 and the selection seed to 0.

### Follow-up runs (section 7)

- **Second selection seed:** `python make_subsets.py <object> 10 1`, then run `<object>_uniform_seed1`, `<object>_random_seed1` and `<object>_clustered_seed1`.
- **Six photographs:** `python make_subsets.py <object> 6`, then run `<object>_uniform_k6` and `<object>_random_k6`.
- **Second training seed:** for each object, `ln -sfn $(readlink -f data/<object>) data/<object>_tseed1` and then `NTR_SEED=1 sbatch -J <object>_tseed1 run_case.sh <object>_tseed1 1`.
- **Learned selector:** `python make_nolan_subsets.py <team repo>/experiments/next_camera/results/selections.csv`, then run `<object>_nolan_uniform` and `<object>_nolan_pose_mlp`.
- **True masks:** after the four 10-photo monkey runs have finished, `python make_truemask.py` copies their scene learning and replaces their estimated masks with the true masks. Then run `sbatch -J monkey_<rule>_truemask run_case.sh monkey_<rule>_truemask 4` for each rule, which starts at the initial shape.
- **One extra photograph:** `python make_subsets.py monkey 8` and `python make_ids.py monkey monkey_k8_plus17 3 7 11 15 33 37 41 45 17`, then run `monkey_uniform_k8` and `monkey_k8_plus17`. `make_ids.py <source> <new case> <view ids>` builds a case from any list of views. A third case with photograph 35 instead of 17 (`monkey_k8_plus35`) failed on a faulty GPU node and was not rerun.

### Scoring and figures

```bash
python surface_metrics.py      # first 20 runs: precision, recall, F-score, Chamfer -> metrics.csv
python win_loss.py             # strategy comparisons from metrics.csv -> win_loss.csv
python stage_metrics.py        # initial vs final surface -> stage_metrics.csv
python mask_iou.py             # estimated vs true masks -> mask_iou.csv (needs stage_metrics.csv)
python visual_hull.py          # visual hulls from the true masks -> visual_hull.csv
python chamfer.py              # Chamfer distance for dog and pig only -> printed (results/chamfer_results.txt)
python score_followups.py      # follow-up runs -> followup_metrics.csv
python make_figures.py         # figures/chamfer_bar.png and figures/pig_meshes.png
python render_dogs.py          # figures/dog_meshes.png
```

The notebook itself computes the Chamfer distance for all four objects in section 2.

## Reproducing the RCTrans runs

1. Clone [RCTrans](https://github.com/arkgao/RCTrans) and download its synthetic data and released results. Each object's data must be in `TransRecon/data/<object>`, and its released masks, predicted correspondences and background in `TransRecon/exp/<object>`, because the subsets reuse them.
2. Copy `rctrans/confs/` into `RCTrans/TransRecon/confs/`, and `rctrans/make_rc_subsets.py`, `rctrans/team_views.py`, `rctrans/run_rc.sh` and `rctrans/score_rctrans.py` into `RCTrans/TransRecon/`.
3. Inside `RCTrans/TransRecon`, run:

```bash
python make_rc_subsets.py
for c in rabbit bowl squirrel; do for s in uniform6 random6 elevation6; do sbatch -J rc_${c}_$s run_rc.sh ${c}_$s confs/optim_trans.conf; done; done
for d in data/*_rayon; do c=$(basename $d); sbatch -J rc_$c run_rc.sh $c confs/optim_trans.conf; done
for d in data/*_rayoff; do c=$(basename $d); sbatch -J rc_$c run_rc.sh $c confs/optim_trans_rayoff.conf; done
python score_rctrans.py        # all 27 runs -> rctrans_metrics.csv
```

`optim_trans.conf` trains with the refracted-direction supervision and `optim_trans_rayoff.conf` without it; both use 5k initialization and 5k refinement steps.

## Running the notebook

Sections 2 to 5 read the reconstructed meshes from `ROOT`, set in the first code cell to the NaturalTransRecon folder (`~/csci2470/NaturalTransRecon` on Oscar). The meshes are not stored in this repository, so change `ROOT` to your NaturalTransRecon folder after reproducing the runs. Sections 7 and 8 only read `results/followup_metrics.csv` and `rctrans/rctrans_metrics.csv`, so they run anywhere.

`score_followups.py` and `score_rctrans.py` sample surface points with a fixed seed (`seed=0`), so rescoring the same meshes gives exactly the same numbers. The scores of the first 20 runs (sections 2 to 6 and the CSV files other than `followup_metrics.csv`) were computed before the seed was fixed, so rescoring them changes the values by about 0.1%, without changing any ranking or conclusion.
