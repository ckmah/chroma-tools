from __future__ import annotations

import numpy as np
from dask.array import from_array
from sklearn import decomposition
from spatialdata import SpatialData
from spatialdata.models import Image3DModel

from chroma_tools import _constants as Ck


def pca(
    sdata: SpatialData,
    *,
    n_components: int = 30,
    log1p: bool = True,
    l2_normalize: bool = True,
    key_table: str = Ck.T_VOXELS,
    out_key: str = "X_pca",
    write_image: bool = True,
    image_key: str = Ck.E_PCA,
) -> None:
    """Run incremental PCA on foreground voxels' gene vectors.

    ``adata.X`` is the per-voxel feature matrix (counts or ``log1p`` counts from
    :func:`~chroma_tools.tl.foreground`). Optionally applies ``log1p`` and L2
    row normalization, then :class:`sklearn.decomposition.IncrementalPCA` in batches
    to produce ``obsm['X_pca']`` and scanpy-style ``adata.uns['pca']``.

    Parameters
    ----------
    sdata
        With ``tables[key_table]`` from :func:`chroma_tools.tl.foreground`.
    n_components
        Requested PCs; may be reduced if fewer samples or features.
    log1p
        If true, apply ``log1p`` to ``X`` (float32).
    l2_normalize
        If true, L2-normalize each row before PCA.
    key_table
        AnnData key (default voxels).
    out_key
        Key to store in ``obsm`` (default ``\"X_pca\"``).

    Raises
    ------
    KeyError
        If the table is missing.
    """
    if key_table not in sdata.tables:
        raise KeyError("Run tl.foreground first; missing voxels table.")
    adata = sdata.tables[key_table]
    X = adata.X
    if hasattr(X, "toarray"):
        Xd = X.toarray().astype(np.float32)
    else:
        Xd = np.asarray(X, dtype=np.float32)
    if log1p:
        Xd = np.log1p(Xd, dtype=np.float32, out=None)
    if l2_normalize:
        nrm = np.linalg.norm(Xd, axis=1, keepdims=True)
        nrm[nrm == 0.0] = 1.0
        Xd = Xd / nrm
    Xd = np.nan_to_num(Xd, nan=0.0, posinf=0.0, neginf=0.0)
    n_rows, n_feat = int(Xd.shape[0]), int(Xd.shape[1])
    n_comp = min(n_components, n_rows, n_feat)
    n_comp = max(1, n_comp)
    pca_ = decomposition.IncrementalPCA(n_components=n_comp)
    # First partial_fit needs batch size >= n_comp (sklearn); keep ~10% stride when possible.
    bs = min(4096, n_rows, max(n_comp, n_rows // 10 or 1))
    for i in range(0, Xd.shape[0], bs):
        pca_.partial_fit(Xd[i : i + bs])
    out = np.empty((Xd.shape[0], n_comp), dtype=np.float32)
    for i in range(0, Xd.shape[0], bs):
        out[i : i + bs] = pca_.transform(Xd[i : i + bs])
    adata.obsm[out_key] = out
    adata.uns["pca"] = {
        "param": {"zero_center": True, "use_highly_variable": False, "n_comps": n_components},
    }

    if not write_image:
        return

    u = sdata.attrs.get(Ck.UNS_KEY, {})
    gshp = u.get("grid_shape_zyx") if isinstance(u, dict) else None
    if gshp is None:
        raise KeyError("Missing chroma grid_shape_zyx (run tl.foreground first).")
    nz, ny, nx = (int(gshp[0]), int(gshp[1]), int(gshp[2]))
    iz = adata.obs["iz"].to_numpy(dtype=np.int64)
    iy = adata.obs["iy"].to_numpy(dtype=np.int64)
    ix = adata.obs["ix"].to_numpy(dtype=np.int64)

    # Materialize RGB-ish PCA volume: (c,z,y,x) with c=3.
    n_use = min(3, int(out.shape[1]))
    vol = np.zeros((3, nz, ny, nx), dtype=np.float32)
    for c in range(n_use):
        col = out[:, c]
        lo = float(np.nanpercentile(col, 2))
        hi = float(np.nanpercentile(col, 98))
        if hi <= lo:
            hi = lo + 1e-6
        vv = np.clip((col - lo) / (hi - lo), 0.0, 1.0).astype(np.float32, copy=False)
        vol[c, iz, iy, ix] = vv

    # Vizarr generic-array requirements: non-YX axes chunk size 1.
    # (c,z,y,x) -> chunks (1,1,*,*)
    yx = (min(ny, 256), min(nx, 256))
    darr = from_array(vol, chunks=(1, 1, yx[0], yx[1]))
    sdata.images[image_key] = Image3DModel.parse(
        darr,
        dims=("c", "z", "y", "x"),
        c_coords=["PC1", "PC2", "PC3"],
        chunks={"c": 1, "z": 1, "y": yx[0], "x": yx[1]},
    )
