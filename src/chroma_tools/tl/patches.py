from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from numpy.typing import NDArray
except ImportError:  # pragma: no cover
    NDArray = object  # type: ignore[misc, assignment]


@dataclass(frozen=True)
class PatchGrid:
    """3D sliding windows over a voxel grid (Z, Y, X)."""

    grid_shape_zyx: tuple[int, int, int]
    patch_size_zyx: tuple[int, int, int]
    stride_zyx: tuple[int, int, int]
    patch_grid_shape_zyx: tuple[int, int, int]
    patch_starts_zyx: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]
    voxel_patch_ids: NDArray[np.int64]

    @property
    def n_patches(self) -> int:
        nz, ny, nx = self.patch_grid_shape_zyx
        return int(nz * ny * nx)


def voxel_to_patch_indices(
    grid_shape_zyx: tuple[int, int, int],
    patch_size_zyx: tuple[int, int, int],
    stride_zyx: tuple[int, int, int],
) -> PatchGrid:
    """Map voxels to patch ids (last writer wins on overlap). Valid full windows only."""
    gz, gy, gx = grid_shape_zyx
    pz, py, px = patch_size_zyx
    sz, sy, sx = stride_zyx
    if pz <= 0 or py <= 0 or px <= 0 or sz <= 0 or sy <= 0 or sx <= 0:
        raise ValueError("patch_size and stride must be positive")

    def _starts(g: int, p: int, s: int) -> np.ndarray:
        if g < p:
            return np.zeros(0, dtype=np.int64)
        return np.arange(0, g - p + 1, s, dtype=np.int64)

    z0 = _starts(gz, pz, sz)
    y0 = _starts(gy, py, sy)
    x0 = _starts(gx, px, sx)
    if z0.size == 0 or y0.size == 0 or x0.size == 0:
        raise ValueError("grid smaller than patch_size along at least one axis")

    patch_grid_shape = (int(z0.size), int(y0.size), int(x0.size))
    ids = np.full((gz, gy, gx), -1, dtype=np.int64)
    pid = 0
    for iz in z0:
        for iy in y0:
            for ix in x0:
                ids[iz : iz + pz, iy : iy + py, ix : ix + px] = pid
                pid += 1
    return PatchGrid(
        grid_shape_zyx=grid_shape_zyx,
        patch_size_zyx=patch_size_zyx,
        stride_zyx=stride_zyx,
        patch_grid_shape_zyx=patch_grid_shape,
        patch_starts_zyx=(z0, y0, x0),
        voxel_patch_ids=ids,
    )


def patch_composition_from_obs(
    patch_grid: PatchGrid,
    iz: NDArray[np.integer],
    iy: NDArray[np.integer],
    ix: NDArray[np.integer],
    labels: pd.Categorical | NDArray[np.str_],
) -> tuple[np.ndarray, list[str]]:
    """Per-patch label histogram; returns proportions (n_patches, n_cats) and categories."""
    cats = list(pd.Series(labels).astype("category").cat.categories)
    cat_codes = pd.Categorical(labels, categories=cats).codes
    n_p = patch_grid.n_patches
    k = len(cats)
    counts = np.zeros((n_p, k), dtype=np.float64)
    pids = patch_grid.voxel_patch_ids[iz, iy, ix]
    for i in range(len(cat_codes)):
        p = int(pids[i])
        if p < 0:
            continue
        counts[p, int(cat_codes[i])] += 1.0
    row_sum = counts.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return counts / row_sum, cats


def patch_mean_obsm(
    patch_grid: PatchGrid,
    iz: NDArray[np.integer],
    iy: NDArray[np.integer],
    ix: NDArray[np.integer],
    matrix: np.ndarray,
) -> np.ndarray:
    """Mean rows of ``matrix`` (n_voxels x n_feat) per patch."""
    n_p, d = patch_grid.n_patches, matrix.shape[1]
    sums = np.zeros((n_p, d), dtype=np.float64)
    cnt = np.zeros(n_p, dtype=np.int64)
    pids = patch_grid.voxel_patch_ids[iz, iy, ix]
    for i in range(matrix.shape[0]):
        p = int(pids[i])
        if p < 0:
            continue
        sums[p] += matrix[i].astype(np.float64)
        cnt[p] += 1
    cnt[cnt == 0] = 1
    return sums / cnt[:, None]
