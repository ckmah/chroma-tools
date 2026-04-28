from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.spatial.distance import jensenshannon


def patch_adjacency_six(patch_grid_shape_zyx: tuple[int, int, int]) -> list[list[int]]:
    """6-neighbor connectivity on patch indices in row-major (z, y, x) order."""
    nz, ny, nx = patch_grid_shape_zyx

    def pid(z: int, y: int, x: int) -> int:
        return (z * ny + y) * nx + x

    adj: list[list[int]] = [[] for _ in range(nz * ny * nx)]
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                i = pid(z, y, x)
                if z > 0:
                    adj[i].append(pid(z - 1, y, x))
                if z + 1 < nz:
                    adj[i].append(pid(z + 1, y, x))
                if y > 0:
                    adj[i].append(pid(z, y - 1, x))
                if y + 1 < ny:
                    adj[i].append(pid(z, y + 1, x))
                if x > 0:
                    adj[i].append(pid(z, y, x - 1))
                if x + 1 < nx:
                    adj[i].append(pid(z, y, x + 1))
    return adj


def patch_shift_composition(
    composition: np.ndarray,
    adj: Sequence[Sequence[int]],
    *,
    agg: Callable[[np.ndarray], float] = np.mean,
) -> np.ndarray:
    """Mean Jensen–Shannon divergence to neighbors for each patch (composition rows sum to 1)."""
    n = composition.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        p = composition[i].astype(np.float64)
        divs = [
            jensenshannon(p, composition[j].astype(np.float64), base=2.0) for j in adj[i]
        ]
        out[i] = agg(np.asarray(divs)) if divs else 0.0
    return out


def patch_shift_pathway(
    pathway_z: np.ndarray,
    adj: Sequence[Sequence[int]],
    *,
    agg: Callable[[np.ndarray], float] = np.mean,
) -> np.ndarray:
    """Mean Euclidean distance of z-scored pathway vectors to neighbors."""
    z = pathway_z.astype(np.float64)
    mu = z.mean(axis=0)
    sd = z.std(axis=0)
    sd[sd == 0] = 1.0
    zn = (z - mu) / sd
    n = zn.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        d = [np.linalg.norm(zn[i] - zn[j]) for j in adj[i]]
        out[i] = agg(np.asarray(d)) if d else 0.0
    return out
