# Learning where to take the next photograph

This experiment addresses the team’s third question about choosing useful views under a fixed photo budget. A small neural network sees the camera positions and, in one variant, the estimated shape derived from the silhouettes acquired so far. It scores each available position before the system opens the next image. The experiment uses the four official NaturalTransRecon synthetic scenes and runs on a CPU. [Team research questions](https://github.com/ryanbrooks816/dl-final-project/blob/c976a46f265b42131d1c4ea342faf9ce87621aa6/src/main.ipynb) · [NaturalTransRecon](https://github.com/arkgao/NaturalTransRecon#download-datasets)

The executed notebook shows how the model chooses a fourth view. The figure summarizes performance and the selection table gives the camera acquisition order for each trial. [Notebook](selection.ipynb) · [Figure](results/next_view_results.png) · [Camera selections](results/selections.csv)

## What the models learned

Average 3D surface error is the symmetric mean distance between sampled surfaces, expressed as a percentage of the ground-truth mesh’s bounding-box diagonal. Lower values indicate closer shapes. All three methods received the same three initial observations for each paired comparison. Each of the four objects contributes ten distinct starting cameras.

| Policy | 5 views | 10 views |
| --- | ---: | ---: |
| Uniform spacing | 1.0243% | 0.6369% |
| Network using camera poses | 0.9975% | 0.6256% |
| Network using poses and the estimated shape | 0.9972% | 0.6448% |

At five views, the two networks gave almost identical mean errors, about 2.6% lower than uniform in relative terms. At ten, the pose-only network had the lowest average and beat uniform in 28 of 40 paired starts. Adding shape features increased average error at ten views. The shape model improved over uniform for 9 of 10 monkey starts at ten views, but its mean error was higher than uniform on the other three objects. There is no consistent advantage for the extra shape features in these data.

## Training and evaluation

- **Supervision.** Intersect silhouette cones on a coarse 48-cell-per-axis grid in the known scene half-ball. At each training state, ask how many currently occupied voxels each candidate’s real mask would eliminate. Divide by the highest available gain in that state to form a target from 0 to 1. Training uses annotated silhouettes for the three training objects. Ground-truth meshes enter only in the separate scoring program.
- **Examples.** Each training object supplies 36 trajectories, mixed evenly across uniform, random and largest-actual-gain continuations. States have three through nine acquired views. We sample 24 candidates per state, giving 6,048 candidate rows per object and 18,144 per fold. Many rows share the same object and state.
- **Models.** A fully connected network with hidden layers of 48 and 24 ReLU units predicts a candidate’s relative gain. Both variants use the same training rows, targets, initialization seed, architecture and fixed 60-epoch Adam schedule. The pose version has seven inputs, including angular and elevation differences. The other adds ten features of the current hull, including its projected area, thickness and sensitivity to erosion as seen from a candidate camera. The feature scaler is fitted separately on each fold’s training data.
- **Test-time choices.** Each fold trains on three objects and evaluates on the fourth. Four cameras per object are excluded from all candidate pools. Each test trajectory starts with a known anchor and two farthest-spaced views. After three views, each policy picks one unused camera at a time. Only after the choice does the simulator open that camera’s mask. Uniform always chooses the farthest direction. The two networks choose their highest-scoring candidate. Ten views include the three initial views. The five-view evaluation uses the prefix of that same trajectory.
- **Independent scoring.** With the selected IDs fixed, carve a 160³ visual hull inside the known unit sphere above the ground plane. Sample 50,000 points on each surface in proportion to triangle area. Average the two directional, unsquared nearest-sample distances and normalize by the ground-truth diagonal. `results/trials.csv` contains all 240 reconstructions. `results/paired.csv` compares surface errors at each matched start. A positive difference in percentage points favors the neural selector.
- **Training objective check.** In a separate post-hoc diagnostic, present all methods with the same 280 partially built hulls along the uniform paths. After recording each next-camera choice, inspect all eligible candidate masks to measure the maximum achievable one-step voxel removal. Uniform obtained 66.3% of that maximum on average, the pose network 75.6% and the shape network 74.1%. These percentages measure a local carving objective. Improving it does not guarantee a more accurate final mesh. `results/gain_diagnostic.csv` preserves the individual decisions.

The experiment uses annotated object outlines and a known scene volume. The team measured RGB-based refractive reconstruction in a separate study. [RGB results](../../reconstruction/chamfer_results.txt) Dog and cloud share identical camera calibrations, giving four objects and three distinct rigs. The matched starts quantify sensitivity to camera placement within these scenes. The results support descriptive comparisons for these objects. They provide limited evidence about other shapes, rigs, initialization seeds or segmentation quality.

## Reproduce

Install the packages into a Python environment. The original versions are in `results/policy_protocol.json`. For an interactive notebook session, install Jupyter in that environment as well. To fetch just the masks, cameras and ground-truth meshes, the downloader requires curl and verifies 317 public files against the included hashes. From the repository root, run the following commands. If you already have the four scene folders locally, pass their parent directory as the data path.

```sh
cd experiments/next_camera
python -m pip install -r requirements.txt
python download_inputs.py data
python test_features.py
python verify_results.py results
python experiment.py --data data --weights results/models --out replay
python verify_results.py replay
python evaluate.py --data data --selections replay/selections.csv --out replay
python diagnose_gain.py --data data --results replay
```

To train the eight checkpoints again, run `python experiment.py --data data --out retrained`, then run the evaluation command using `retrained/selections.csv`. Rerunning camera selection from the included weights reproduced the entire saved acquisition log in the original environment. The frozen IDs also let you evaluate different reconstruction methods on exactly the same photos. Tiny numerical differences can affect choices among tied angles across platforms.

The data originate in the official [pig](https://drive.google.com/drive/folders/1Tv0Q1MeptgkqruQkW4rlpAKLyiR8zskz), [dog](https://drive.google.com/drive/folders/1sAnC7JG80bejwTq7IsYgptgnd4jhLL4G), [cloud](https://drive.google.com/drive/folders/140uQz1MkU6XqsIYK-aTVjBMj0LphmjKA) and [monkey](https://drive.google.com/drive/folders/1RdV74KvcxdHp_Qc-hxgrJkLM1uir5R09) scene folders.
