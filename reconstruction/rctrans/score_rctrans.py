import os
import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

N = 100000
OUT = 'rctrans_metrics.csv'
CASES = [
    'rabbit_uniform6', 'rabbit_random6', 'rabbit_elevation6',
    'bowl_uniform6', 'bowl_random6', 'bowl_elevation6',
    'squirrel_uniform6', 'squirrel_random6', 'squirrel_elevation6',
    'rabbit_seed0_rayon', 'rabbit_seed0_rayoff', 'rabbit_seed1_rayon', 'rabbit_seed1_rayoff',
    'rabbit_seed2_rayon', 'rabbit_seed2_rayoff',
    'cat_seed0_rayon', 'cat_seed0_rayoff', 'cat_seed1_rayon', 'cat_seed1_rayoff',
    'cat_seed3_rayon', 'cat_seed3_rayoff',
    'hand_seed0_rayon', 'hand_seed0_rayoff', 'hand_seed1_rayon', 'hand_seed1_rayoff',
    'hand_seed2_rayon', 'hand_seed2_rayoff',
]


def sample(mesh):
    np.random.seed(0)
    points, faces = trimesh.sample.sample_surface(mesh, N)
    return points


rows = []
for case in sorted(CASES):
    path = f'exp/{case}/optim_trans/meshes/00005000.ply'

    if not os.path.exists(path):
        rows.append({'case': case})
        continue

    ref = trimesh.load(f'data/{case}/gt.ply', force='mesh')
    diag = np.linalg.norm(ref.extents)
    threshold = 0.01 * diag

    ref_points = sample(ref)
    points = sample(trimesh.load(path, force='mesh'))

    d1 = cKDTree(ref_points).query(points)[0]
    d2 = cKDTree(points).query(ref_points)[0]

    precision = (d1 < threshold).mean()
    recall = (d2 < threshold).mean()
    total = precision + recall
    f_score = 2 * precision * recall / total if total > 0 else 0.0
    chamfer = d1.mean() + d2.mean()

    rows.append({'case': case, 'chamfer': chamfer, 'precision': precision,
                 'recall': recall, 'f_score': f_score})
    print(f'{case:24s} chamfer = {chamfer:.4f}   f_score = {f_score:.3f}')

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)