from __future__ import annotations

import numpy as np

import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets import make_synthetic_starmap


def test_foreground_uses_counts_without_kde():
    df = make_synthetic_starmap(
        n_molecules=5000, n_genes=10, n_cells=3, volume=(4, 16, 16), seed=1
    )
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    s = ch.pp.voxelize(s, voxel_size=(1.0, 1.0, 1.0))
    assert Ck.E_KDE not in s.images
    s = ch.tl.foreground(s, percentile=10, log1p_features=False)
    assert Ck.T_VOXELS in s.tables
    ad = s.tables[Ck.T_VOXELS]
    assert ad.X.shape[0] > 0
    assert ad.X.shape[1] == len(ad.var_names)
    u = s.attrs["chroma"]
    nz, ny, nx = u["grid_shape_zyx"]
    vol = s.images[Ck.E_COUNTS].data.compute()
    iz, iy, ix = ad.obs["iz"].to_numpy(), ad.obs["iy"].to_numpy(), ad.obs["ix"].to_numpy()
    row0 = vol[:, iz[0], iy[0], ix[0]].astype(np.float32)
    np.testing.assert_array_equal(np.asarray(ad.X[0, :]), row0)
