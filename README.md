# Viewpoint Selection for Transparent Object Reconstruction

CSCI 2470 final project — Kyle Lu, Ryan Brooks, Nolan McCloskey.

Transparent objects are difficult to reconstruct from photographs because they refract and reflect light. This project investigates how the **selection of camera viewpoints** affects 3D reconstruction accuracy, particularly when the number of photographs is limited.

We compare geometric viewpoint selection strategies, evaluate their effect on transparent-object reconstruction, and develop learned next-best-view selectors that predict which additional photograph would be most useful given the views already acquired.

Full reconstruction experiments use [NaturalTransRecon](https://github.com/arkgao/NaturalTransRecon) and [RCTrans](https://github.com/arkgao/RCTrans). Visual hulls provide a computationally inexpensive way to investigate geometric viewpoint utility independently of refractive reconstruction.

## Research investigations

The project is organized around three notebooks, which contain the experimental methodology, visualizations, results, and discussion.

### 1. Camera coverage — [main.ipynb](src/main.ipynb)

How well do different camera selections represent the available viewing directions?

- Compare uniform, clustered, random, and elevation-based selection.
- Visualize camera arrangements and their corresponding photographs.
- Measure angular coverage across different objects, camera budgets, and selection seeds.

### 2. Reconstruction accuracy — [reconstruction.ipynb](src/reconstruction.ipynb)

Does better camera coverage lead to more accurate transparent-object reconstruction?

- Compare reconstructed surfaces under fixed camera budgets and investigate the effect of additional photographs.
- Examine the contribution of silhouette estimation, shape initialization, and refractive refinement.
- Isolate reconstruction limitations through reference-mask substitution, visual hull reconstruction, and refracted-direction supervision.
- Evaluate synthetic objects against reference geometry and real objects against held-out silhouettes.

### 3. Learned viewpoint selection — [selection.ipynb](src/selection.ipynb)

Can a model predict which viewpoint will improve a reconstruction beyond geometric selection alone?

A visual-hull teacher generates training targets by measuring the reconstruction improvement associated with each candidate camera. Learned selectors are evaluated on held-out objects, through sequential acquisition, and against measured gains from full transparent-object reconstruction.

The notebook investigates three approaches:

- **Initial selectors:** encode camera poses and optionally RGB observations, comparing mean pooling against attention over acquired views.
- **Reconstruction-aware adaptation:** use frozen model features and residual regression to adapt visual-hull gain predictions to measured reconstruction gains.
- **Relative pose estimation:** encode relationships between candidate and acquired camera directions and apply attention across candidates, rather than relying on absolute camera pose embeddings.

## Repository structure

```text
src/
  main.ipynb                   Camera coverage and geometric selection
  reconstruction.ipynb         Reconstruction analysis
  selection.ipynb              Learned selection and transfer evaluation
  oscar_connect.ipynb          Remote reconstruction job management

  camera_geometry.py           Camera calibration, poses, and angular coverage
  selection_data.py            Scene loading and visual-hull supervision
  silhouettes.py               Silhouette projection and geometric constraints
  reconstruction_results.py    Loading and validation of reconstruction results
  download_data.py             TransparentShapeDataset preparation
  config.py                    Shared paths and settings

  nbv/
    view_selection.py          Initial neural selectors, training, and evaluation
    relative_pose_estimation.py Relative camera geometry and candidate attention
    selection_transfer.py      Adaptation to measured reconstruction gains
    selection_helpers.py       Input and result verification utilities

  runner/
    ntr.py                     NaturalTransRecon reconstruction pipeline
    rctrans.py                 RCTrans reconstruction pipeline
    surface.py                 Surface accuracy metrics
    train_appearance.py        NaturalTransRecon appearance training
    run_files.py               Reconstruction job preparation
    oscar.py                   Remote execution and file transfers
    slurm/                     GPU setup and job launchers

reconstruction/                Standalone reconstruction studies and scripts
experiments/                   Independent silhouette and next-view experiments
results/                       Saved measurements, model weights, meshes, and masks
runs/                          Archived reconstruction jobs and artifacts
figures/                       Model architecture and evaluation illustrations
```

### Additional experiments

The [reconstruction/](reconstruction/) directory contains standalone reconstruction scripts, a separate [analysis notebook](reconstruction/reconstruction.ipynb), and utilities for camera subsets, surface scoring, mask evaluation, and shape initialization analysis.

The [experiments/](experiments/) directory contains two complementary investigations:

| Experiment                                    | Description                                                                                                               |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| [ten_view_hulls](experiments/ten_view_hulls/) | Compares camera selection strategies using annotated silhouettes across repeated ten-view trials.                         |
| [next_camera](experiments/next_camera/)       | Evaluates a separate MLP-based next-view selector using camera geometry and optional features of the current visual hull. |

These experiments helped to further explore the project and complement findings in the `src` directory but use different setup and evaluation. Our results are complied across all experiments.

## Setup

### Local analysis

Create a Python 3.12 environment from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open the notebooks in `src/` using the new environment as the kernel and `src/` as the working directory. Start with `main.ipynb`, then proceed to `reconstruction.ipynb` and `selection.ipynb`.

The notebooks use saved experimental results where available. The selection notebook also provides options to retrain the models, regenerate supervision, and replay camera acquisitions.

### Datasets

Download the datasets required by the investigation you want to run. Dataset locations are configured in [src/config.py](src/config.py).

| Dataset                                                                                                      | Location                          | Usage                                              |
| ------------------------------------------------------------------------------------------------------------ | --------------------------------- | -------------------------------------------------- |
| [NaturalTransRecon](https://drive.google.com/drive/folders/1Fotb4KSm-aH-CAvHHPTlCVLmTFvgWRvr?usp=drive_link) | `data/ntr/syn/`, `data/ntr/real/` | Camera coverage, synthetic and real reconstruction |
| [RCTrans](https://drive.google.com/drive/folders/15g7lB6r1XMR8gNZi_8rZKjg2vkZpAdKy)                          | `data/rctrans/`                   | Refractive reconstruction and optical supervision  |
| [TransparentShapeDataset](https://github.com/lzqsd/TransparentShapeDataset)                                  | `data/transparent_shapes/`        | Training and evaluating learned selectors          |

The TransparentShapeDataset subset can be downloaded automatically:

```bash
python src/download_data.py
```

### Reconstruction and reproduction

Full reconstruction was performed on Oscar computing cluster. The shared workers in `src/runner/` prepare camera subsets, execute reconstruction pipelines, and measure their resulting surfaces.

Use the included NaturalTransRecon implementation in `reconstruction/NaturalTransRecon/`. For RCTrans, clone the upstream implementation into the location expected by its worker:

```bash
git clone https://github.com/arkgao/RCTrans.git rabbit-rctrans-v1
sbatch src/runner/slurm/setup.slurm
```

The shared Slurm launcher is [`gpu.slurm`](src/runner/slurm/gpu.slurm); [`run_files.py`](src/runner/run_files.py) prepares inputs from saved reconstruction selections. [`oscar_connect.ipynb`](src/oscar_connect.ipynb) provides an interface for remote job management.

Saved reconstruction measurements and selection experiments are kept in [`results/`](results/), including the experiment registries and selector checkpoints. For the independent CPU-based silhouette experiments, see the [experiment overview](experiments/README.md) and [next-camera reproduction instructions](experiments/next_camera/README.md).

## Findings

- Clustered viewpoints generally produce worse reconstructions than well-distributed viewpoints. Among well-distributed selections, angular coverage alone is not a reliable predictor of reconstruction accuracy.
- Silhouette quality and shape initialization substantially influence the recovered geometry. Refractive refinement does not necessarily recover a poor initial surface.
- Learned selectors can improve visual-hull reconstruction, particularly at smaller acquisition budgets. Explicitly modeling relative and antipodal camera relationships improves geometric selection without requiring RGB information.
- Improvements under visual-hull supervision do not consistently transfer to full refractive reconstruction. Adaptation to measured reconstruction gains and the tested optical descriptors do not consistently improve acquisition decisions.

The main limitation is that the full reconstruction experiments cover relatively few objects and camera arrangements. Predicting the value of a photograph requires accounting for both the geometric constraints it introduces and the reconstruction algorithm's ability to extract and integrate its optical information.
