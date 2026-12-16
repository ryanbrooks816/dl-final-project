import os
import cv2
import numpy as np
import pandas as pd

OBJECTS = ['cloud', 'dog', 'monkey', 'pig']
RUNS = ['baseline', 'uniform', 'elevation', 'random', 'clustered']

rows = []
for obj in OBJECTS:
    for run in RUNS:
        name = obj if run == 'baseline' else f'{obj}_{run}'
        est_dir = f'exp/{name}/export_mask/mask'
        true_dir = f'data/{name}/mask'
        ious = []
        for e, t in zip(sorted(os.listdir(est_dir)), sorted(os.listdir(true_dir))):
            true = cv2.imread(f'{true_dir}/{t}', 0) > 127
            est = cv2.resize(cv2.imread(f'{est_dir}/{e}', 0), (true.shape[1], true.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
            ious.append((est & true).sum() / (est | true).sum())
        rows.append({'object': obj, 'run': run, 'mask_iou': np.mean(ious), 'worst_mask_iou': np.min(ious)})

df = pd.DataFrame(rows).merge(pd.read_csv('stage_metrics.csv')[['object', 'run', 'initial_f']], on=['object', 'run'], how='left')
df.to_csv('mask_iou.csv', index=False)
print(df.round(3).to_string(index=False))