import os
import shutil
import sys
from pathlib import Path

import numpy as np

NTR_SYN_ROOT = Path("../data/ntr/syn")

src = NTR_SYN_ROOT / sys.argv[1]
k = int(sys.argv[2]) if len(sys.argv) > 2 else 10
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0

cams = np.load(f'{src}/cameras_sphere.npz')
n = len(os.listdir(f'{src}/image'))

rng = np.random.default_rng(0)
held_out = sorted(rng.choice(n, 4, replace=False).tolist())
pool = np.array([i for i in range(n) if i not in held_out])

centers = []
for i in range(n):
    P = (cams[f'world_mat_{i}'] @ cams[f'scale_mat_{i}'])[:3, :4]
    c = np.linalg.svd(P)[2][-1]
    centers.append(c[:3] / c[3])
d = np.array(centers) - np.array([0.0, 0.0, 0.5])
d = d / np.linalg.norm(d, axis=1, keepdims=True)


def choose_views(strategy, k=10, seed=0):
    cand = d[pool]
    rng = np.random.default_rng(seed)
    if strategy == 'random':
        chosen = rng.choice(len(pool), k, replace=False).tolist()
    elif strategy == 'clustered':
        anchor = int(rng.integers(len(pool)))
        chosen = np.argsort(-(cand @ cand[anchor]), kind='stable')[:k].tolist()
    elif strategy == 'uniform':
        chosen = [int(rng.integers(len(pool)))]
        closest = cand @ cand[chosen[0]]
        while len(chosen) < k:
            scores = closest.copy()
            scores[chosen] = np.inf
            nxt = int(np.argmin(scores))
            chosen.append(nxt)
            closest = np.maximum(closest, cand @ cand[nxt])
    elif strategy == 'elevation':
        h = np.arcsin(np.clip(cand[:, 2], -1, 1))
        chosen = [int(np.argmin(abs(h - np.median(h))))]
        while len(chosen) < k:
            theta = np.arccos(np.clip(cand @ cand[chosen].T, -1, 1))
            scores = np.min(abs(h[:, None] - h[chosen]), axis=1) + 0.1 * np.min(theta, axis=1)
            scores[chosen] = -np.inf
            chosen.append(int(np.argmax(scores)))
    return sorted(pool[chosen].tolist())


for s in ['uniform', 'clustered', 'random', 'elevation']:
    views = choose_views(s, k, seed)
    # Stage the generated subset in the upstream runner's working directory.
    k_tag = '' if k == 10 else f'_k{k}'
    seed_tag = '' if seed == 0 else f'_seed{seed}'
    dst = Path('data') / f'{src.name}_{s}{k_tag}{seed_tag}'
    for sub in ['image', 'mask', 'normal']:
        os.makedirs(f'{dst}/{sub}', exist_ok=True)
        files = sorted(os.listdir(f'{src}/{sub}'))
        for new, old in enumerate(views):
            ext = os.path.splitext(files[old])[1]
            shutil.copy(f'{src}/{sub}/{files[old]}', f'{dst}/{sub}/{new:03d}{ext}')
    out = {key: cams[key] for key in cams.files if not key.split('_')[-1].isdigit()}
    for new, old in enumerate(views):
        for key in cams.files:
            name, idx = key.rsplit('_', 1)
            if idx == str(old):
                out[f'{name}_{new}'] = cams[key]
    np.savez(f'{dst}/cameras_sphere.npz', **out)
    shutil.copy(f'{src}/object_sphere.npz', dst)
    shutil.copy(f'{src}/gt.ply', dst)
    print(dst, views, len(out))