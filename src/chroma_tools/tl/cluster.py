from __future__ import annotations

import numpy as np
from dask.array import from_array
from evoc import EVoC
from spatialdata import SpatialData
from spatialdata.models import Labels3DModel

from chroma_tools import _constants as Ck
from chroma_tools._copy import maybe_copy_sdata
from chroma_tools._sdata_attrs import chroma_section, merge_chroma


def cluster_embed(
    sdata: SpatialData,
    *,
    key_table: str = Ck.T_VOXELS,
    use_rep: str = "X_pca",
    key_added: str = "evoc",
    key_clusters: str = Ck.E_CLUSTERS,
    copy: bool = False,
    base_min_cluster_size: int = 50,
    n_neighbors: int = 15,
    min_samples: int = 5,
    approx_n_clusters: int | None = None,
    base_n_clusters: int | None = None,
    max_layers: int = 10,
    noise_level: float = 0.5,
    n_epochs: int = 50,
    random_state: int | None = None,
) -> SpatialData:
    """Cluster voxels in embedding space (EVoC) and project labels onto a 3D label volume.

    Fits :class:`evoc.EVoC` on ``obsm[use_rep]`` (typically PCA from :func:`chroma_tools.tl.pca`)
    to assign a cluster id per foreground voxel, stores the labels in ``adata.obs[key_added]``,
    and encodes a ``labels[...]`` 3D layer where 0 = background, ``k+1`` = cluster ``k``,
    and noise (EVoC -1) maps to 0. Updates ``chroma`` with cluster counts.

    The signature mirrors :class:`evoc.EVoC` (``base_min_cluster_size`` through
    ``random_state``) for those hyperparameters.

    Parameters
    ----------
    sdata
        With voxels table and a representation in ``obsm[use_rep]`` (e.g. PCA).
    key_table, use_rep
        AnnData and representation keys.
    key_added
        ``adata.obs`` column for integer cluster / noise labels.
    key_clusters
        ``labels`` key for the 3D cluster label array (uint32 per voxel).
    copy
        If true, copy ``sdata`` first.

    Returns
    -------
    spatialdata.SpatialData

    Raises
    ------
    KeyError
        If the voxels table, ``obsm[use_rep]``, or foreground metadata is missing.
    ValueError
        If the embedding is not 2D.
    """
    s = maybe_copy_sdata(sdata, copy=copy)
    if key_table not in s.tables:
        raise KeyError("Missing voxels table.")
    adata = s.tables[key_table]
    if use_rep not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{use_rep}']; run tl.pca first.")

    X = adata.obsm[use_rep]
    if not isinstance(X, np.ndarray):
        X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"Expected adata.obsm['{use_rep}'] to be 2D; got shape {X.shape}.")

    # EVoC selects distance metric from dtype; float32/64 -> cosine (typical embeddings)
    if X.dtype not in (np.float32, np.float64, np.int8, np.uint8):
        X = X.astype(np.float32, copy=False)

    clusterer = EVoC(
        base_min_cluster_size=base_min_cluster_size,
        n_neighbors=n_neighbors,
        min_samples=min_samples,
        approx_n_clusters=approx_n_clusters,
        base_n_clusters=base_n_clusters,
        max_layers=max_layers,
        noise_level=noise_level,
        n_epochs=n_epochs,
        random_state=random_state,
    )
    labels = clusterer.fit_predict(X)
    adata.obs[key_added] = labels.astype(np.int32)
    adata.uns["evoc_cluster_layers"] = [
        np.asarray(L, dtype=np.int32) for L in clusterer.cluster_layers_
    ]
    ps = getattr(clusterer, "persistence_scores_", None)
    if ps is not None:
        adata.uns["evoc_persistence_scores"] = np.asarray(ps, dtype=np.float64)
    u = chroma_section(s)
    gshp = u.get("grid_shape_zyx")
    if gshp is None or Ck.E_FOREGROUND not in s.labels:
        raise KeyError("Missing grid shape or labels['foreground'].")
    nz, ny, nx = (int(gshp[0]), int(gshp[1]), int(gshp[2]))
    cl = np.zeros((nz, ny, nx), dtype=np.uint32)
    z = adata.obs["iz"].to_numpy()
    y = adata.obs["iy"].to_numpy()
    x = adata.obs["ix"].to_numpy()
    # +1 so 0 is background; EVoC labels are -1 (noise) or 0..K-1
    lab = adata.obs[key_added].to_numpy().astype(np.int32, copy=False)
    codes = np.where(lab >= 0, lab + 1, 0).astype(np.uint32, copy=False)
    cl[z, y, x] = codes
    d_r = from_array(cl, chunks=cl.shape)
    s.labels[key_clusters] = Labels3DModel.parse(  # type: ignore[call-arg]
        d_r, dims=("z", "y", "x"), chunks=cl.shape
    )
    n_clusters = int(len(np.unique(labels[labels >= 0])))
    n_noise = int(np.sum(labels < 0))
    merge_chroma(s, **{**u, "n_evoc_clusters": n_clusters, "n_evoc_noise": n_noise})
    return s
