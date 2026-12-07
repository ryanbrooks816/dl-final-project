import os
import shutil
import cv2
import numpy as np

kernel = np.ones((5, 5), np.uint8)
for run in ['uniform', 'elevation', 'random', 'clustered']:
    src = f'monkey_{run}'
    dst = f'monkey_{run}_truemask'
    if not os.path.exists(f'data/{dst}'):
        os.symlink(os.path.abspath(f'data/{src}'), f'data/{dst}')
    shutil.copytree(f'exp/{src}/stage1', f'exp/{dst}/stage1', dirs_exist_ok=True)
    os.makedirs(f'exp/{dst}/export_mask/mask', exist_ok=True)
    os.makedirs(f'exp/{dst}/export_mask/margin', exist_ok=True)
    for i, f in enumerate(sorted(os.listdir(f'data/{src}/mask'))):
        m = ((cv2.imread(f'data/{src}/mask/{f}', 0) > 127) * 255).astype(np.uint8)
        cv2.imwrite(f'exp/{dst}/export_mask/mask/{i:03d}.png', m)
        cv2.imwrite(f'exp/{dst}/export_mask/margin/{i:03d}.png', cv2.dilate(m, kernel) - cv2.erode(m, kernel))
    print(dst, len(os.listdir(f'exp/{dst}/export_mask/mask')), 'true masks')