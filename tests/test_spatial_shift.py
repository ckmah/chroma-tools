from __future__ import annotations

import numpy as np

from chroma_tools.tl.spatial_shift import patch_adjacency_six, patch_shift_composition


def test_six_neighbor_adjacency_3d_grid():
    adj = patch_adjacency_six(patch_grid_shape_zyx=(3, 4, 5))
    assert len(adj) == 3 * 4 * 5
    pid = 1 * (4 * 5) + 2 * 5 + 3
    nbrs = adj[pid]
    assert len(nbrs) <= 6


def test_patch_shift_composition_runs():
    adj = patch_adjacency_six((2, 2, 1))
    comp = np.array(
        [[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]],
        dtype=np.float64,
    )
    s = patch_shift_composition(comp, adj)
    assert s.shape == (4,)
