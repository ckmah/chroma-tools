from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import convolve
from spatialdata import SpatialData

from chroma_tools import _constants as Ck
from chroma_tools._sdata_attrs import chroma_section


def composition(
    sdata: SpatialData,
    *,
    key_table: str = Ck.T_VOXELS,
    celltype_key: str = "celltype_pred",
    kernel_size_zyx: tuple[int, int, int] = (5, 5, 5),
    out_key: str = "comp",
    out_celltypes_key: str = "comp_celltypes",
) -> None:
    """Compute per-voxel local cell-type composition on a fixed (z,y,x) box kernel.

    Stores:
    - ``sdata.tables[key_table].obsm[out_key]`` as ``(n_voxels, n_celltypes)`` float32
    - ``sdata.tables[key_table].uns[out_celltypes_key]`` as list[str]
    """
    ad = sdata.tables[key_table]
    if celltype_key not in ad.obs:
        raise KeyError(f"Missing adata.obs[{celltype_key!r}]")
    u = chroma_section(sdata)
    gshp = u.get("grid_shape_zyx")
    if gshp is None:
        raise KeyError("Missing chroma grid_shape_zyx.")
    nz, ny, nx = (int(gshp[0]), int(gshp[1]), int(gshp[2]))

    kz, ky, kx = (int(kernel_size_zyx[0]), int(kernel_size_zyx[1]), int(kernel_size_zyx[2]))
    if kz <= 0 or ky <= 0 or kx <= 0:
        raise ValueError("kernel_size_zyx must be positive.")

    cat = pd.Categorical(ad.obs[celltype_key])
    cats = [str(x) for x in cat.categories]
    codes = cat.codes.astype(np.int32, copy=False)
    if len(cats) == 0:
        raise ValueError("No cell types found (empty categories).")

    iz = ad.obs["iz"].to_numpy(dtype=np.int64)
    iy = ad.obs["iy"].to_numpy(dtype=np.int64)
    ix = ad.obs["ix"].to_numpy(dtype=np.int64)
    if not (len(iz) == len(iy) == len(ix) == codes.shape[0]):
        raise ValueError("iz/iy/ix length mismatch with celltype vector.")

    kernel = np.ones((kz, ky, kx), dtype=np.float32)
    comp = np.zeros((ad.n_obs, len(cats)), dtype=np.float32)

    for ci in range(len(cats)):
        m = codes == ci
        if not np.any(m):
            continue
        vol = np.zeros((nz, ny, nx), dtype=np.float32)
        vol[iz[m], iy[m], ix[m]] = 1.0
        den = convolve(vol, kernel, mode="constant", cval=0.0)
        comp[:, ci] = den[iz, iy, ix].astype(np.float32, copy=False)

    row_sum = comp.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    comp = comp / row_sum

    ad.obsm[out_key] = comp
    ad.uns[out_celltypes_key] = cats

