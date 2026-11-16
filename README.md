# Transparent Object Reconstruction Camera View Experiments

Follows the [NaturalTransRecon](https://github.com/arkgao/NaturalTransRecon) implementation for reconstruction. The notebook `src/main.ipynb` is inteded for running camera view experiments.

Can also look into [NeTO](https://github.com/xxlong0/NeTO) and [RCTrans](https://github.com/arkgao/RCTrans).

## Setup

Currently using Python 3.12 for the `.venv`.

```bash
# From the directory containing this README
python -m pip install -r requirements.txt
mkdir -p reconstruction data plans
# Clone the original published implementation
git clone https://github.com/arkgao/NaturalTransRecon.git reconstruction/NaturalTransRecon
# Install the published model's requirement in CUDA environment
pip install -r reconstruction/NaturalTransRecon/requirements.txt
```

Download the [dataset link in the original README](https://drive.google.com/drive/folders/1Fotb4KSm-aH-CAvHHPTlCVLmTFvgWRvr?usp=drive_link)/

The expected structure inside the root `data` is:

```
data
  data
  result
  README.md
```
