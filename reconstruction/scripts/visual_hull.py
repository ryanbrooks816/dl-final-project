import os
import cv2
import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

OBJECTS = ['cloud', 'dog', 'monkey', 'pig']
RUNS = ['baseline', 'uniform', 'elevation', 'random', 'clustered']
N = 100000
axis = np.linspace(-1.05, 1.05, 128)
grid = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
grid_h = np.c_[grid, np.ones(len(grid))]


def sample(mesh):
    np.random.seed(0)
    return trimesh.sample.sample_surface(mesh, N)[0]


rows = []
for obj in OBJECTS:
    ref = trimesh.load(f'data/{obj}/gt.ply', force='mesh')
    diag = np.linalg.norm(ref.extents)
    ref_p = sample(ref)
    for run in RUNS:
        name = obj if run == 'baseline' else f'{obj}_{run}'
        cams = np.load(f'data/{name}/cameras_sphere.npz')
        masks = [cv2.imread(f'data/{name}/mask/{f}', 0) > 127 for f in sorted(os.listdir(f'data/{name}/mask'))]
        inside = np.ones(len(grid), bool)
        for i, m in enumerate(masks):
            P = (cams[f'world_mat_{i}'] @ cams[f'scale_mat_{i}'])[:3, :4]
            uvw = grid_h @ P.T
            u = np.round(uvw[:, 0] / uvw[:, 2]).astype(int)
            v = np.round(uvw[:, 1] / uvw[:, 2]).astype(int)
            ok = (uvw[:, 2] > 0) & (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
            hit = np.zeros(len(grid), bool)
            hit[ok] = m[v[ok], u[ok]]
            inside &= hit
        verts, faces, _, _ = marching_cubes(inside.reshape(128, 128, 128).astype(np.float32), 0.5)
        verts = verts * (axis[1] - axis[0]) + axis[0]
        scale = cams['scale_mat_0']
        hull = trimesh.Trimesh(verts * scale[0, 0] + scale[:3, 3], faces)
        p = sample(hull)
        d1 = cKDTree(ref_p).query(p)[0]
        d2 = cKDTree(p).query(ref_p)[0]
        precision = (d1 < 0.01 * diag).mean()
        recall = (d2 < 0.01 * diag).mean()
        f_score = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        rows.append({'object': obj, 'run': run, 'precision': precision, 'recall': recall,
                     'f_score': f_score, 'chamfer_norm': (d1.mean() + d2.mean()) / 2 / diag})

df = pd.DataFrame(rows)
df.to_csv('visual_hull.csv', index=False)
print(df.pivot(index='run', columns='object', values='f_score').loc[RUNS].round(3))