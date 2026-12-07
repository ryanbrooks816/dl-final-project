from pathlib import Path

import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NTR_SYN_ROOT = Path("../data/ntr/syn")


names = ['baseline', 'uniform', 'elevation', 'random', 'clustered']
dog = [0.0053, 0.0066, 0.0068, 0.0077, 0.3899]
pig = [0.0072, 0.0123, 0.0171, 0.0341, 0.0386]
x = np.arange(5)
plt.figure(figsize=(8, 4))
plt.bar(x - 0.2, dog, 0.4, label='dog')
plt.bar(x + 0.2, pig, 0.4, label='pig')
plt.xticks(x, names)
plt.yscale('log')
plt.ylabel('Chamfer distance (lower = better)')
plt.title('Reconstruction error: 10 photos per strategy vs all photos')
plt.legend()
plt.tight_layout()
plt.savefig('chamfer_bar.png', dpi=150)

cases = ['gt', '', '_uniform', '_clustered', '_random', '_elevation']
fig = plt.figure(figsize=(18, 3))
for i, s in enumerate(cases):
    path = NTR_SYN_ROOT / 'pig/gt.ply' if s == 'gt' else f'exp/pig{s}/optim_trans/meshes/00050000.ply'
    p = trimesh.load(path).sample(20000)
    ax = fig.add_subplot(1, 6, i + 1, projection='3d')
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=0.2, c=p[:, 2], cmap='viridis')
    ax.set_title('gt' if s == 'gt' else 'pig' + s)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=45)
    ax.axis('off')
plt.savefig('pig_meshes.png', dpi=150)