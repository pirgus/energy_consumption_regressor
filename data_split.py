import numpy as np
from scipy.spatial import cKDTree

def create_cubes(coords_xyz, n_bins = 5, min_samples = 4):
    bins_x = np.linspace(coords_xyz[:, 0].min(), coords_xyz[:, 0].max(), n_bins + 1)
    bins_y = np.linspace(coords_xyz[:, 1].min(), coords_xyz[:, 1].max(), n_bins + 1)
    bins_z = np.linspace(coords_xyz[:, 2].min(), coords_xyz[:, 2].max(), n_bins + 1)

    ix = np.clip(np.digitize(coords_xyz[:, 0], bins_x) - 1, 0, n_bins - 1)
    iy = np.clip(np.digitize(coords_xyz[:, 1], bins_y) - 1, 0, n_bins - 1)
    iz = np.clip(np.digitize(coords_xyz[:, 2], bins_z) - 1, 0, n_bins - 1)

    voxel_ids = ix * (n_bins ** 2) + iy * n_bins + iz

    unique_values, countings = np.unique(voxel_ids, return_counts=True)
    valid_cubes = unique_values[countings >= min_samples]
    sparse_cubes = unique_values[countings < min_samples]

    if len(sparse_cubes) > 0:
        valid_centroids = np.array([
            coords_xyz[voxel_ids == cid].mean(axis=0) for cid in valid_cubes
        ])
        tree = cKDTree(valid_centroids)

        for cid in sparse_cubes:
            mask = (voxel_ids == cid)
            _, nearest_idx = tree.query(coords_xyz[mask])
            voxel_ids[mask] = valid_cubes[nearest_idx]

    return voxel_ids



