from __future__ import annotations

import numpy as np

import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets import make_synthetic_starmap


def test_cluster_embed_stores_evoc_cluster_layers_in_uns():
    df = make_synthetic_starmap(
        n_molecules=8000, n_genes=12, n_cells=5, volume=(5, 20, 20), seed=2
    )
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    ch.pp.voxelize(s, voxel_size=(1.0, 1.0, 1.0))
    ch.tl.foreground(s, percentile=5)
    ch.tl.pca(s, n_components=8, log1p=True, l2_normalize=True)
    ch.tl.evoc(s, base_min_cluster_size=10, n_neighbors=10, random_state=0)
    ad = s.tables[Ck.T_VOXELS]
    assert "evoc_cluster_layers" in ad.uns
    layers = ad.uns["evoc_cluster_layers"]
    assert isinstance(layers, list) and len(layers) >= 1
    n = ad.n_obs
    for layer in layers:
        assert np.asarray(layer).shape == (n,)
