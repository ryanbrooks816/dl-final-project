import os
import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

OBJECTS = ['cloud', 'dog', 'monkey', 'pig']
RUNS = ['baseline', 'uniform', 'elevation', 'random', 'clustered']
N = 100000


def sample(mesh):
    np.random.seed(0)
    points, faces = trimesh.sample.sample_surface(mesh, N)
    return points, mesh.face_normals[faces]


rows = []
for obj in OBJECTS:
    ref = trimesh.load(f'data/{obj}/gt.ply', force='mesh')
    diag = np.linalg.norm(ref.extents)
    ref_p, ref_n = sample(ref)
    for run in RUNS:
        name = obj if run == 'baseline' else f'{obj}_{run}'
        path = f'exp/{name}/optim_trans/meshes/00050000.ply'
        if not os.path.exists(path):
            rows.append({'object': obj, 'run': run, 'f_score': 0.0})
            continue
        p, n = sample(trimesh.load(path, force='mesh'))
        d1, i1 = cKDTree(ref_p).query(p)
        d2, i2 = cKDTree(p).query(ref_p)
        precision = (d1 < 0.01 * diag).mean()
        recall = (d2 < 0.01 * diag).mean()
        f_score = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        normal = (np.abs((n * ref_n[i1]).sum(1)).mean() + np.abs((ref_n * n[i2]).sum(1)).mean()) / 2
        rows.append({'object': obj, 'run': run, 'precision': precision, 'recall': recall, 'f_score': f_score,
                     'chamfer_norm': (d1.mean() + d2.mean()) / 2 / diag, 'normal_consistency': normal})

df = pd.DataFrame(rows)
df.to_csv('metrics.csv', index=False)
print(df.pivot(index='run', columns='object', values='f_score').loc[RUNS].round(3))