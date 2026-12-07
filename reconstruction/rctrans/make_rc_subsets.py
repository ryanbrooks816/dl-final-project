import sys
import os
import shutil
import numpy as np
sys.path.insert(0, os.path.expanduser('~/dl-final-project/experiments/ten_view_hulls'))
from team_views import camera_geometry, choose_views


def make(obj, tag, ids):
    src = f'data/{obj}'
    dst = f'data/{obj}_{tag}'
    esrc = f'exp/{obj}'
    edst = f'exp/{obj}_{tag}'
    os.makedirs(f'{edst}/export_mask/mask', exist_ok=True)
    os.makedirs(f'{edst}/export_mask/margin', exist_ok=True)
    os.makedirs(f'{edst}/pred_correspondence', exist_ok=True)
    os.makedirs(f'{edst}/render_background', exist_ok=True)

    for folder in ['image', 'normal']:
        os.makedirs(f'{dst}/{folder}', exist_ok=True)
        files = sorted(os.listdir(f'{src}/{folder}'))
        for j, i in enumerate(ids):
            shutil.copy(f'{src}/{folder}/{files[i]}', f'{dst}/{folder}/{j:03d}.png')

    for name in ['object_sphere.npz', 'gt.ply', 'min_z.txt']:
        shutil.copy(f'{src}/{name}', dst)
    shutil.copy(f'{esrc}/render_background/envmap.png', f'{edst}/render_background/')

    cams = np.load(f'{src}/cameras_sphere.npz')
    new = {}
    for j, i in enumerate(ids):
        for key in cams.files:
            if key.endswith(f'_{i}'):
                new[key[:-len(str(i))] + str(j)] = cams[key]
    np.savez(f'{dst}/cameras_sphere.npz', **new)

    for part in ['mask', 'margin']:
        for j, i in enumerate(ids):
            old = f'{esrc}/export_mask/{part}/{i:03d}.png'
            shutil.copy(old, f'{edst}/export_mask/{part}/{j:03d}.png')

    for name in ['out_dir.npy', 'valid_mask.npy']:
        arr = np.load(f'{esrc}/pred_correspondence/{name}', mmap_mode='r')
        np.save(f'{edst}/pred_correspondence/{name}', arr[ids])
    print(obj, tag, list(ids))


def setup(obj):
    n = len(os.listdir(f'data/{obj}/image'))
    directions = camera_geometry(f'data/{obj}/cameras_sphere.npz', n, (0, 0, 0))[1]
    held = np.random.default_rng(0).choice(n, 4, replace=False)
    eligible = np.setdiff1d(np.arange(n), held)
    return directions, eligible


for obj in ['rabbit', 'bowl', 'squirrel']:
    directions, eligible = setup(obj)
    pool = choose_views(directions, eligible, 10, 'uniform', 0)
    for strategy in ['uniform', 'random', 'elevation']:
        make(obj, f'{strategy}6', choose_views(directions, pool, 6, strategy, 0))

for obj in ['rabbit', 'cat', 'hand']:
    directions, eligible = setup(obj)
    seen = []
    seed = 0
    while len(seen) < 3:
        ids = choose_views(directions, eligible, 10, 'uniform', seed)
        if list(ids) not in seen:
            seen.append(list(ids))
            make(obj, f'seed{seed}_rayon', ids)
            make(obj, f'seed{seed}_rayoff', ids)
        seed += 1