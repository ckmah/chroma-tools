"""Shared chunk-size utilities for chroma dask arrays."""
from __future__ import annotations

CHUNK_TARGET_MB: float = 10.0
_BYTES_PER_FLOAT32: int = 4


def spatial_chunks(
    shape: tuple[int, int, int, int],
    target_mb: float = CHUNK_TARGET_MB,
) -> tuple[int, int, int, int]:
    """Return ``(1, z, y, x)`` dask chunks targeting *target_mb* MB per gene (float32).

    Gene chunk is always 1 so each gene's volume is an independent task.
    The spatial budget is distributed as a cube: equal voxel counts along z,
    y, and x, each capped to the actual extent.  When the tissue is smaller
    than the target (common for small datasets), the chunk covers the full
    spatial extent of that gene.

    Parameters
    ----------
    shape
        ``(n_genes, nz, ny, nx)`` — the shape of the 4-D volume.
    target_mb
        Desired chunk size in megabytes for a single gene slice.

    Returns
    -------
    tuple[int, int, int, int]
        ``(1, z_chunk, y_chunk, x_chunk)`` with each spatial dimension ≤ its extent.
    """
    _, nz, ny, nx = shape
    target_voxels = int(target_mb * 1024 * 1024 / _BYTES_PER_FLOAT32)
    # Distribute budget equally across z, y, x (cube root), then cap to extent.
    side = max(1, round(target_voxels ** (1 / 3)))
    z_chunk = min(nz, side)
    remaining = max(1, target_voxels // z_chunk)
    yx = max(1, round(remaining ** 0.5))
    return (1, z_chunk, min(ny, yx), min(nx, yx))
