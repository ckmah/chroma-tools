from __future__ import annotations

import numpy as np
from sklearn import decomposition
from spatialdata import SpatialData

from chroma_tools import _constants as Ck
from chroma_tools._copy import maybe_copy_sdata


def pca(
    sdata: SpatialData,
    *,
    n_components: int = 30,
    log1p: bool = True,
    l2_normalize: bool = True,
    key_table: str = Ck.T_VOXELS,
    copy: bool = False,
) -> SpatialData:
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
    copy
        If true, copy ``sdata`` first.

    Returns
    -------
    spatialdata.SpatialData
        Voxels table updated in place with ``X_pca``.

    Raises
    ------
    KeyError
        If the table is missing.
    """
    s = maybe_copy_sdata(sdata, copy=copy)
    if key_table not in s.tables:
        raise KeyError("Run tl.foreground first; missing voxels table.")
    adata = s.tables[key_table]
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
    adata.obsm["X_pca"] = out
    adata.uns["pca"] = {
        "param": {"zero_center": True, "use_highly_variable": False, "n_comps": n_components},
    }
    return s
