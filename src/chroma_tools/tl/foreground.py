from __future__ import annotations

import anndata as ad
import dask.array as da
import numpy as np
import pandas as pd
from dask.array import from_array
from spatialdata import SpatialData
from spatialdata.models import Labels3DModel, TableModel

from chroma_tools import _constants as Ck
from chroma_tools._copy import maybe_copy_sdata
from chroma_tools._sdata_attrs import chroma_section, merge_chroma


def foreground(
    sdata: SpatialData,
    *,
    percentile: float = 25.0,
    key_counts: str = Ck.E_COUNTS,
    log1p_features: bool = True,
    copy: bool = False,
) -> SpatialData:
    """Binarize tissue from total per-voxel counts, then build voxels :class:`anndata.AnnData`.

    Sums ``images[key_counts]`` over genes to get a total-count 3D volume, takes a percentile
    of positive voxels for the threshold, writes ``labels['foreground']`` with instance labels,
    and ``tables['voxels']`` with rows = foreground voxels, ``.X`` = per-gene features (raw counts
    or ``log1p`` of counts), and ``obsm['spatial_3d']`` in microns. Requires
    :func:`~chroma_tools.pp.voxelize` (``images['counts']`` and chroma metadata).

    Parameters
    ----------
    sdata
        ``SpatialData`` with ``images['counts']`` from :func:`~chroma_tools.pp.voxelize`.
    percentile
        Threshold is this percentile of positive ``sum_g counts`` voxels (0--100;
        higher = stricter foreground = fewer voxels).
    key_counts
        Image key for the gene x Z x Y x volume (default ``"counts"``).
    log1p_features
        If true, apply ``log1p`` to each voxel's count vector before storing in ``adata.X``.
    copy
        If true, copy ``sdata`` first.

    Returns
    -------
    spatialdata.SpatialData

    Raises
    ------
    KeyError
        If the counts image or ``chroma`` metadata from voxelize is missing.
    ValueError
        If all voxels are zero or the mask is empty.
    """
    s = maybe_copy_sdata(sdata, copy=copy)
    if key_counts not in s.images:
        raise KeyError(f"Missing images['{key_counts}']; run pp.voxelize first.")
    u = chroma_section(s)
    if "voxel_size_zyx_um" not in u or "index_origin_zyx" not in u:
        raise KeyError("Missing chroma uns metadata from pp.voxelize.")
    vz, vy, vx = u["voxel_size_zyx_um"]  # type: ignore[misc]
    oz, oy, ox = u["index_origin_zyx"]  # type: ignore[misc]

    img = s.images[key_counts]
    d = img.data
    total: da.Array = d.sum(axis=0)
    t = total.compute()
    pos = t[t > 0]
    if pos.size == 0:
        raise ValueError("All voxels are zero; check voxelize / input data.")
    thr = float(np.percentile(pos, percentile))
    mask = t >= thr
    nz, ny, nx = mask.shape
    n = int(np.count_nonzero(mask))
    if n == 0:
        raise ValueError("No foreground voxels at this threshold.")

    flat = np.flatnonzero(mask.ravel(order="C"))
    inst = np.zeros(nz * ny * nx, dtype=np.uint32)
    inst[flat] = np.arange(1, n + 1, dtype=np.uint32)
    r = inst.reshape((nz, ny, nx), order="C")
    d_r = from_array(r, chunks=mask.shape)
    lab = Labels3DModel.parse(d_r, dims=("z", "y", "x"), chunks=mask.shape)  # type: ignore[call-arg]
    s.labels[Ck.E_FOREGROUND] = lab  # type: ignore[assignment]

    zz, yy, xx = np.where(mask)
    g = int(d.shape[0])
    d2 = d.reshape((g, nz * ny * nx))
    raw_fg = d2[:, flat].compute()
    X = np.ascontiguousarray(raw_fg.T, dtype=np.float32)
    if log1p_features:
        X = np.log1p(X, dtype=np.float32, out=None)
    zc = (oz + zz + 0.5) * float(vz)
    yc = (oy + yy + 0.5) * float(vy)
    xc = (ox + xx + 0.5) * float(vx)
    spatial_3d = np.column_stack([zc, yc, xc])

    obs = pd.DataFrame(
        {
            "instance_id": np.arange(1, n + 1, dtype=np.int64),
            "region": pd.Categorical(["foreground"] * n, categories=["foreground"]),
            "iz": zz.astype(np.int32),
            "iy": yy.astype(np.int32),
            "ix": xx.astype(np.int32),
        }
    )
    gidx = img.coords["c"].values
    adata = ad.AnnData(X, obs=obs, dtype=np.float32, var=pd.DataFrame(index=gidx))
    adata.obsm["spatial_3d"] = spatial_3d.astype(np.float32)
    adata = TableModel.parse(
        adata,
        region="foreground",
        region_key="region",
        instance_key="instance_id",
    )
    s.tables[Ck.T_VOXELS] = adata
    merge_chroma(
        s,
        **{
            **u,
            "foreground_percentile": float(percentile),
            "foreground_threshold": thr,
            "n_foreground_voxels": n,
            "grid_shape_zyx": (nz, ny, nx),
        },
    )
    return s
