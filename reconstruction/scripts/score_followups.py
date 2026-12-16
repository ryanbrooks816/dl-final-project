import os
import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

N = 100000
CASES = [
    'cloud_uniform_seed1', 'cloud_random_seed1', 'cloud_clustered_seed1',
    'dog_uniform_seed1', 'dog_random_seed1', 'dog_clustered_seed1',
    'monkey_uniform_seed1', 'monkey_random_seed1', 'monkey_clustered_seed1',
    'pig_uniform_seed1', 'pig_random_seed1', 'pig_clustered_seed1',
    'cloud_tseed1', 'dog_tseed1', 'monkey_tseed1', 'pig_tseed1',
    'cloud_uniform_k6', 'cloud_random_k6', 'dog_uniform_k6', 'dog_random_k6',
    'monkey_uniform_k6', 'monkey_random_k6', 'pig_uniform_k6', 'pig_random_k6',
    'cloud_nolan_uniform', 'cloud_nolan_pose_mlp', 'dog_nolan_uniform', 'dog_nolan_pose_mlp',
    'monkey_nolan_uniform', 'monkey_nolan_pose_mlp', 'pig_nolan_uniform', 'pig_nolan_pose_mlp',
    'monkey_uniform_truemask', 'monkey_elevation_truemask',
    'monkey_random_truemask', 'monkey_clustered_truemask',
    'monkey_uniform_k8', 'monkey_k8_plus17', 'monkey_k8_plus35',
]


def sample(mesh):
    np.random.seed(0)
    points, faces = trimesh.sample.sample_surface(mesh, N)
    return points


rows = []
for case in sorted(CASES):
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