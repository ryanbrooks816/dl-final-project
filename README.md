# Viewpoint Selection for Transparent Object Reconstruction

CSCI 2470 final project: Kyle Lu, Ryan Brooks, Nolan McCloskey.

Transparent objects refract and reflect light, so their 3D shape is hard to recover from photographs. Prior work (for example NeTO) varies *how many* photographs are used. We fix the number of photographs and study *where they are taken from*: which camera arrangements give the most accurate reconstruction, and whether refraction information or a learned selector can choose better views than geometric coverage.

Reconstruction follows [NaturalTransRecon](https://github.com/arkgao/NaturalTransRecon). [RCTrans](https://github.com/arkgao/RCTrans) is used to test the value of refracted-ray information. [NeTO](https://github.com/xxlong0/NeTO) is related work.

## Research questions

|      | Question                                                     | Where it is answered                                         |
| ---- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| RQ1  | Do different selection strategies give different angular coverage of the object? | `src/main.ipynb`, `experiments/ten_view_hulls/`              |
| RQ2  | Under a fixed photo budget, does better coverage give more accurate reconstruction? | `reconstruction/reconstruction.ipynb`, `src/reconstruction.ipynb` |
| RQ3  | Can refraction information or a learned selector choose better views than geometric coverage? | `src/selection.ipynb`, `experiments/next_camera/`, `reconstruction/rctrans/` |

## Repository layout

```
src/                       analysis notebooks and shared code
  main.ipynb               camera coverage of each selection strategy (RQ1)
  reconstruction.ipynb     reconstruction accuracy analysis (RQ2, RQ3)
  selection.ipynb          learned view selection (RQ3)
  camera_geometry.py       camera centres and viewing directions
  view_selection.py        selection strategies
  silhouettes.py           silhouette and visual hull helpers
  config.py                shared paths and settings
experiments/
  ten_view_hulls/          silhouette (visual hull) study over 20 selection seeds
  next_camera/             learned next-view selector (pose MLP)
reconstruction/            NaturalTransRecon runs on Oscar (GPU)
  reconstruction.ipynb     results and findings of the runs
  make_subsets.py          10-photo subsets for each strategy
  make_nolan_subsets.py    subsets from the learned selector's picks
  make_ids.py              a subset from an explicit list of cameras
  make_truemask.py         a run that uses the true object masks
  run_case.sh              Slurm job: full pipeline for one subset
  chamfer.py               Chamfer distance against the ground-truth mesh
  surface_metrics.py       Chamfer, F-score, precision, recall
  win_loss.py              strategy-against-strategy comparison
  stage_metrics.py         accuracy before and after refinement
  mask_iou.py              estimated masks against true masks
  visual_hull.py           visual hull from the true masks of the chosen views
  results/                 scored result tables (CSV)
  rctrans/                 RCTrans subsets and Slurm job
```

## Setup

### Analysis notebooks (CPU, local)

Uses Python 3.12 in a `.venv`.

```bash
# From the directory containing this README
python -m pip install -r requirements.txt
mkdir -p reconstruction data plans
# Clone the original published implementation (code only; our scripts sit next to it in reconstruction/)
git clone https://github.com/arkgao/NaturalTransRecon.git reconstruction/NaturalTransRecon
```

### Reconstruction runs (GPU, Brown Oscar)

NaturalTransRecon uses a conda environment with Python 3.10 and PyTorch 2.0.1 + CUDA 11.8, one NVIDIA L40S per run.

```bash
conda create -n csci2470 python=3.10
conda activate csci2470
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r NaturalTransRecon/requirements.txt
```

The scripts in `reconstruction/` are copied into the NaturalTransRecon folder and run from there. Two small changes to NaturalTransRecon are needed:

- `export_mask.py`: skip masks that already exist, so a restarted job does not redo them.
- `exp_runner.py`, `init_shape.py`, `optim_transparent.py`, `export_texture.py`, `export_mask.py`: read the training seed from the `NTR_SEED` environment variable (default 0) instead of a fixed `SEED = 0`.

RCTrans uses a separate environment, `rctrans`: a copy of `csci2470` plus

```bash
pip install kaolin==0.15.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.0.1_cu118.html
```

## Data

- **NaturalTransRecon**: [download](https://drive.google.com/drive/folders/1Fotb4KSm-aH-CAvHHPTlCVLmTFvgWRvr?usp=drive_link). We use the synthetic objects: dog and cloud (108 photographs each, same camera rig), monkey (48) and pig (45).
- **RCTrans**: [download](https://drive.google.com/drive/folders/15g7lB6r1XMR8gNZi_8rZKjg2vkZpAdKy). We use the synthetic rabbit, bowl, squirrel, cat and hand (`data/syn`), with the authors' released masks and predicted ray directions (`result/syn`).

The expected structure inside the root `data` is:

```
data
  data
  result
  README.md
```

## Experiment protocol

| Setting                    | Value                                                        |
| -------------------------- | ------------------------------------------------------------ |
| Held-out views             | 4 per object, holdout seed 0, never used for training        |
| Photo budget               | 10 photographs per run; follow-ups use 6, and 8 plus one added view |
| Strategies                 | uniform (farthest-first), clustered (one side), random, elevation (spread across heights), learned (pose MLP), all photographs as baseline |
| NaturalTransRecon training | 50k / 20k / 50k steps (paper: 300k / 100k / 300k), identical for every run |
| RCTrans training           | 5k initial shape + 5k refinement, released masks and ray directions |
| RCTrans settings           | 6 views chosen from a pool of 10 (uniform, random, elevation); 10 uniform views over 3 selection seeds with ray supervision on and off |
| Metrics                    | Chamfer distance; F-score, precision and recall at 1% of the bounding-box diagonal; mask IoU; visual hull F-score |

## Reproducing the runs

### NaturalTransRecon (from the NaturalTransRecon folder on Oscar)

```bash
# 1. Build the subsets for one object: python make_subsets.py <object> [k] [seed]
python make_subsets.py dog

# 2. Submit one subset as a batch job: run_case.sh <case> <start step, 1 = from the beginning>
sbatch -J dog_uniform run_case.sh dog_uniform 1

# 3. Score the finished runs
python surface_metrics.py
python win_loss.py
python stage_metrics.py
python mask_iou.py
python visual_hull.py

# 4. Open reconstruction/reconstruction.ipynb for tables, figures and findings
```

A run takes about 3 hours on one L40S. Set `NTR_SEED=1` before `sbatch` to repeat a run with a different training seed.

### RCTrans (from `RCTrans/TransRecon` on Oscar)

```bash
python make_rc_subsets.py
sbatch -J rc_rabbit_uniform6 run_rc.sh rabbit_uniform6 confs/optim_trans.conf
sbatch -J rc_rabbit_seed0_rayoff run_rc.sh rabbit_seed0_rayoff confs/optim_trans_rayoff.conf
```

`confs/optim_trans_rayoff.conf` is `confs/optim_trans.conf` with `corres_weight = 0.0`. RCTrans expects a lighting image at `exp/<case>/render_background/envmap.png`, which the released results do not include; a plain gray image is used, which does not change the shape because the color loss weight is 0. A run takes about 17 minutes.

### Silhouette study and learned selector

See `experiments/ten_view_hulls/` (for example `python run.py --seeds 20`) and `experiments/next_camera/README.md`.

## Main findings

- With the same number of photographs, clustered views are far worse than well-spread views on every object.
- Among the well-spread strategies (uniform, elevation, random) the differences are small.
- Refinement does not fix a poor starting shape: the gap between good and bad views is the same before and after refinement.
- The monkey's 10-photograph failures come from wrong estimated masks, not from the viewpoints: a visual hull from the true masks of the same views recovers the shape.

Details are in `reconstruction/reconstruction.ipynb`.

## Limitations

- NaturalTransRecon training was shortened for every run, so absolute errors are higher than in the paper.
- Most strategies were reconstructed with one selection seed; follow-up runs add a second seed.
- All objects are synthetic, and dog and cloud share the same camera rig.