import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure

def _clip_polygon(polygon, plane, offset=0):
    """Clip a polygon to the positive half-space in homogeneous image coordinates."""
    if not len(polygon):
        return polygon
    
    distances = polygon @ plane - offset
    clipped = []

    for i, end in enumerate(polygon):
        start = polygon[i - 1]
        a, b = distances[i - 1], distances[i]
        if (a >= 0) != (b >= 0):
            clipped.append(start + (end - start) * (a / (a - b)))
        if b >= 0:
            clipped.append(end)

    return np.asarray(clipped)


def project_silhouette(mesh, projection, image_size):
    """Rasterize the union of projected mesh triangles in the input image frame."""
    points = mesh.vertices @ projection[:, :3].T + projection[:, 3]
    if not np.isfinite(points).all():
        raise ValueError('Expected finite projected mesh vertices')
    
    width, height = image_size
    depth = points[:, 2]
    near = max(float(np.max(np.abs(depth))), np.finfo(float).tiny) * 1e-6

    # Clip in homogeneous coordinates so near-camera faces never rasterize at huge pixel coordinates
    planes = [
        (np.array([0, 0, 1]), near),
        (np.array([1, 0, 0.5]), 0),
        (np.array([-1, 0, width - 0.5]), 0),
        (np.array([0, 1, 0.5]), 0),
        (np.array([0, -1, height - 0.5]), 0)
    ]
    
    inside = np.column_stack([points @ plane >= offset for plane, offset in planes])
    face_inside = inside[mesh.faces]
    fully_visible = face_inside.all(axis=(1, 2))
    fully_outside = (~face_inside).all(axis=1).any(axis=1)
    visible = points[mesh.faces[fully_visible]]
 
    figure = Figure(figsize=(width, height), dpi=1)
    canvas = FigureCanvasAgg(figure)
    
    axis = figure.add_axes((0, 0, 1, 1), xlim=(-0.5, width - 0.5), ylim=(height - 0.5, -0.5))
    axis.set_axis_off()
    axis.add_collection(PolyCollection(visible[:, :, :2] / visible[:, :, 2:3], facecolors='black', edgecolors='none', antialiaseds=False))
    
    crossing = mesh.faces[~fully_visible & ~fully_outside]
    
    if len(crossing):
        clipped = []
        for face in crossing:
            polygon = points[face]
            for plane, offset in planes:
                polygon = _clip_polygon(polygon, plane, offset)
            if len(polygon) >= 3:
                clipped.append(polygon[:, :2] / polygon[:, 2:3])
        axis.add_collection(PolyCollection(clipped, facecolors='black', edgecolors='none', antialiaseds=False))
    
    canvas.draw()

    return np.asarray(canvas.buffer_rgba())[:, :, 0] < 128


def silhouette_support(points, projection, mask, *, near=0.0):
    """Keep grid points that project inside the foreground silhouette."""
    pixels = points @ projection[:, :3].T + projection[:, 3]
    front = pixels[:, 2] > near
    x, y = np.rint(pixels[:, :2] / np.where(front, pixels[:, 2], 1)[:, None]).astype(int).T

    height, width = mask.shape
    inside = front & (x >= 0) & (x < width) & (y >= 0) & (y < height)

    support = np.zeros(len(points), dtype=bool)
    support[inside] = mask[y[inside], x[inside]]
    return support
