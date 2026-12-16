import glob
import os
import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

N = 100000


def sample(mesh):
    np.random.seed(0)
    points, faces = trimesh.sample.sample_surface(mesh, N)
    return points


rows = []
for log in sorted(glob.glob('logs/*_1013*.log')):
    case = os.path.basename(log).rsplit('_', 1)[0]
    obj = case.split('_')[0]
    path = f'exp/{case}/optim_trans/meshes/00050000.ply'

    if not os.path.exists(path):
        rows.append({'case': case})
        continue

    ref = trimesh.load(f'data/{obj}/gt.ply', force='mesh')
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
    print(f'{case:32s} chamfer = {chamfer:.4f}   f_score = {f_score:.3f}')

df = pd.DataFrame(rows)
df.to_csv('followup_metrics.csv', index=False)