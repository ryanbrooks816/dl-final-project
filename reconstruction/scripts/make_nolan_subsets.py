import os
import csv
import shutil
import numpy as np

sel = os.path.expanduser('~/dl-final-project/experiments/next_camera/results/selections.csv')
for row in csv.DictReader(open(sel)):
    if row['seed'] != '0' or row['method'] not in ['uniform', 'pose_mlp']:
        continue
    views = [int(v) for v in row['ordered_ids'].split()]
    src = f"data/{row['scene']}"
    dst = f"data/{row['scene']}_nolan_{row['method']}"
    cams = np.load(f'{src}/cameras_sphere.npz')
    for sub in ['image', 'mask', 'normal']:
        os.makedirs(f'{dst}/{sub}', exist_ok=True)
        files = sorted(os.listdir(f'{src}/{sub}'))
        for new, old in enumerate(views):
            ext = os.path.splitext(files[old])[1]
            shutil.copy(f'{src}/{sub}/{files[old]}', f'{dst}/{sub}/{new:03d}{ext}')
    out = {k: cams[k] for k in cams.files if not k.split('_')[-1].isdigit()}
    for new, old in enumerate(views):
        for k in cams.files:
            name, idx = k.rsplit('_', 1)
            if idx == str(old):
                out[f'{name}_{new}'] = cams[k]
    np.savez(f'{dst}/cameras_sphere.npz', **out)
    shutil.copy(f'{src}/object_sphere.npz', dst)
    shutil.copy(f'{src}/gt.ply', dst)
    print(dst, views, len(out))