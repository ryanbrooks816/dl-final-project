import os
import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

OBJECTS = ['cloud', 'dog', 'monkey', 'pig']
RUNS = ['baseline', 'uniform', 'elevation', 'random', 'clustered']
N = 100000


def sample(path):
    np.random.seed(0)
    return trimesh.sample.sample_surface(trimesh.load(path, force='mesh'), N)[0]


def f_score(points, ref, diag):
    precision = (cKDTree(ref).query(points)[0] < 0.01 * diag).mean()
    recall = (cKDTree(points).query(ref)[0] < 0.01 * diag).mean()
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


rows = []
for obj in OBJECTS:
    ref_mesh = trimesh.load(f'data/{obj}/gt.ply', force='mesh')
    diag = np.linalg.norm(ref_mesh.extents)
    ref = sample(f'data/{obj}/gt.ply')
    for run in RUNS:
        name = obj if run == 'baseline' else f'{obj}_{run}'
        folder = f'exp/{name}/optim_trans/meshes'
        if not os.path.exists(f'{folder}/00050000.ply'):
            continue
        initial = f_score(sample(f'{folder}/00000000.ply'), ref, diag)
        final = f_score(sample(f'{folder}/00050000.ply'), ref, diag)
        rows.append({'object': obj, 'run': run, 'initial_f': initial, 'final_f': final, 'refinement_gain': final - initial})

df = pd.DataFrame(rows)
df.to_csv('stage_metrics.csv', index=False)
print(df.round(3).to_string(index=False))
print('runs that got worse during refinement:', (df.refinement_gain < 0).sum(), 'of', len(df))