from __future__ import annotations

import numpy as np
import pandas as pd
from dask.array import from_array
from spatialdata import SpatialData
from spatialdata.models import Image3DModel

from chroma_tools import _constants as Ck
from chroma_tools._chunks import CHUNK_TARGET_MB, spatial_chunks
from chroma_tools._copy import maybe_copy_sdata
from chroma_tools._sdata_attrs import merge_chroma

try:
    from numpy.typing import NDArray
except ImportError:  # pragma: no cover
    NDArray = object  # type: ignore[assignment, misc]


def _bin_molecules(
    p: pd.DataFrame, voxel_size_zyx: tuple[float, float, float]
) -> tuple[NDArray[np.uint32], list[str], dict[str, object], tuple[int, int, int]]:
    vz, vy, vx = voxel_size_zyx
    bz = np.floor(np.asarray(p["z"], dtype=np.float64) / vz).astype(np.int64)
    by = np.floor(np.asarray(p["y"], dtype=np.float64) / vy).astype(np.int64)
    bx = np.floor(np.asarray(p["x"], dtype=np.float64) / vx).astype(np.int64)
    bz_min, by_min, bx_min = int(bz.min()), int(by.min()), int(bx.min())
    iz, iy, ix = bz - bz_min, by - by_min, bx - bx_min
    nz, ny, nx = int(iz.max()) + 1, int(iy.max()) + 1, int(ix.max()) + 1
    gser = p["gene"]
    if isinstance(gser.dtype, pd.CategoricalDtype) or str(gser.dtype) == "category":
        categories = gser.cat.categories
        if not categories.is_monotonic_increasing:
            categories = categories.sort_values()
        gene_list: list[str] = [str(x) for x in list(categories)]
    else:
        gene_list = sorted([str(x) for x in gser.unique().tolist()])
    g_to_i = {g: i for i, g in enumerate(gene_list)}
    gi = gser.map(g_to_i).to_numpy(np.int32)
    vol = np.zeros((len(gene_list), nz, ny, nx), dtype=np.uint32)
    np.add.at(vol, (gi, iz, iy, ix), 1)
    meta: dict[str, object] = {
        "voxel_size_zyx_um": (float(vz), float(vy), float(vx)),
        "index_origin_zyx": (int(bz_min), int(by_min), int(bx_min)),
    }
    return vol, gene_list, meta, (nz, ny, nx)


def voxelize(
    sdata: SpatialData,
    *,
    voxel_size: tuple[float, float, float] = (2.0, 5.0, 5.0),
    chunk_mb: float = CHUNK_TARGET_MB,
    copy: bool = False,
) -> SpatialData:
    """Bin transcript coordinates from points into a per-gene 3D count volume.

    Reads ``sdata.points[...]`` (columns ``x``, ``y``, ``z``, ``gene`` in microns),
    maps each hit to a voxel of size ``(vz, vy, vx)`` along ``(z, y, x)`` using
    ``floor`` division (negative coordinates bin correctly), and writes
    ``images['counts']`` with shape ``(n_genes, Z, Y, X)`` and Dask chunking. Updates
    ``.attrs['chroma']`` with ``voxel_size_zyx_um`` and index origin. Requires
    :func:`chroma_tools.io.from_molecules_dataframe` or
    :func:`chroma_tools.io.read_starmap` first.

    Parameters
    ----------
    sdata
        ``SpatialData`` with transcript points.
    voxel_size
        Physical size of one voxel in microns, ``(z, y, x)``.
    chunk_mb
        Target chunk size in MB for each gene slice (float32).  Gene chunk is
        always 1; spatial chunk dimensions are computed to fill *chunk_mb* MB
        per chunk, distributing budget equally across z, y, x.  Defaults to
        ``chroma_tools._chunks.CHUNK_TARGET_MB`` (10 MB).
    copy
        If true, copy ``sdata`` before writing.

    Returns
    -------
    spatialdata.SpatialData
        Same object (or a copy) with ``images['counts']`` and chroma metadata.

    Raises
    ------
    ValueError
        If there are no transcript rows.
    """
    s = maybe_copy_sdata(sdata, copy=copy)
    ddf = s.points[Ck.T_POINTS]  # type: ignore[assignment]
    p = ddf[["x", "y", "z", "gene"]].compute()  # type: ignore[union-attr]
    if len(p) == 0:
        raise ValueError("No transcript rows to voxelize.")
    vol, gene_list, meta, _shape_zyx = _bin_molecules(p, voxel_size)
    ch = spatial_chunks(vol.shape, target_mb=chunk_mb)
    dask_vol = from_array(vol, chunks=ch)
    img_ = Image3DModel.parse(  # type: ignore[call-arg]
        dask_vol, dims=("c", "z", "y", "x"), c_coords=gene_list, chunks=ch
    )
    s.images[Ck.E_COUNTS] = img_  # type: ignore[assignment] / validated by model
    merge_chroma(s, **{**meta, "n_genes": len(gene_list)})
    return s
