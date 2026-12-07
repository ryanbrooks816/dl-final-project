import os
import sys
import shutil
import numpy as np

src = f'data/{sys.argv[1]}'
dst = f'data/{sys.argv[2]}'
views = [int(v) for v in sys.argv[3:]]
cams = np.load(f'{src}/cameras_sphere.npz')
for sub in ['image', 'mask', 'normal']:
    os.makedirs(f'{dst}/{sub}', exist_ok=True)
    files = sorted(os.listdir(f'{src}/{sub}'))
    for new, old in enumerate(views):
        ext = os.path.splitext(files[old])[1]
        shutil.copy(f'{src}/{sub}/{files[old]}', f'{dst}/{sub}/{new:03d}{ext}')
out = {k: cams[k] for k in cams.files if not k.split('_')[-1].isdigit()}
for new, old in enumerate(views):
    for key in cams.files:
        name, idx = key.rsplit('_', 1)
        if idx == str(old):
            out[f'{name}_{new}'] = cams[key]
np.savez(f'{dst}/cameras_sphere.npz', **out)
shutil.copy(f'{src}/object_sphere.npz', dst)
shutil.copy(f'{src}/gt.ply', dst)
print(dst, views, len(out))