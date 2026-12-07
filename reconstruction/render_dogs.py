from pathlib import Path

import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NTR_SYN_ROOT = Path("../data/ntr/syn")


cases = ['gt', 'dog', 'dog_uniform', 'dog_clustered', 'dog_random', 'dog_elevation']
fig = plt.figure(figsize=(18, 3))
for i, c in enumerate(cases):
    path = NTR_SYN_ROOT / 'dog/gt.ply' if c == 'gt' else f'exp/{c}/optim_trans/meshes/00050000.ply'
    p = trimesh.load(path).sample(20000)
    ax = fig.add_subplot(1, 6, i + 1, projection='3d')
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=0.2, c=p[:, 2], cmap='viridis')
    ax.set_title(c)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=45)
    ax.axis('off')
plt.savefig('dog_meshes.png', dpi=150)