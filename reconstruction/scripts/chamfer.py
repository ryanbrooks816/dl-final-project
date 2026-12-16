from pathlib import Path

import trimesh
from scipy.spatial import cKDTree

NTR_SYN_ROOT = Path("../data/ntr/syn")


for obj in ['dog', 'pig']:
    gt = trimesh.load(NTR_SYN_ROOT / obj / 'gt.ply').sample(100000)
    for s in ['', '_uniform', '_clustered', '_random', '_elevation']:
        p = trimesh.load(f'exp/{obj}{s}/optim_trans/meshes/00050000.ply').sample(100000)
        d1 = cKDTree(gt).query(p)[0].mean()
        d2 = cKDTree(p).query(gt)[0].mean()
        print(f'{obj}{s:12s} chamfer = {d1 + d2:.4f}')