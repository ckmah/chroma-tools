from __future__ import annotations

import numpy as np
import pandas as pd

from chroma_tools.tl.patches import patch_composition_from_obs, voxel_to_patch_indices


def test_patch_cover_grid_non_overlapping():
    out = voxel_to_patch_indices(
        grid_shape_zyx=(8, 8, 8),
        patch_size_zyx=(4, 4, 4),
        stride_zyx=(4, 4, 4),
    )
    assert out.patch_grid_shape_zyx == (2, 2, 2)
    assert out.voxel_patch_ids.shape == (8, 8, 8)
    assert (out.voxel_patch_ids >= 0).all()


def test_patch_composition():
    grid = voxel_to_patch_indices((4, 4, 4), (2, 2, 2), (2, 2, 2))
    iz = np.array([0, 0, 2, 2], dtype=np.int64)
    iy = np.array([0, 1, 0, 1], dtype=np.int64)
    ix = np.array([0, 0, 0, 0], dtype=np.int64)
    lab = pd.Categorical(["a", "a", "b", "b"])
    comp, cats = patch_composition_from_obs(grid, iz, iy, ix, lab)
    assert "a" in cats and "b" in cats
    assert comp.shape[0] == grid.n_patches
