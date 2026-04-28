from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets import make_synthetic_starmap


def test_end_to_end_zarr():
    df = make_synthetic_starmap(
        n_molecules=2000, n_genes=20, n_cells=4, volume=(6, 32, 32), seed=0
    )
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    s = ch.pp.voxelize(s, voxel_size=(0.2, 0.5, 0.5))
    s = ch.tl.foreground(s, percentile=5)
    s = ch.tl.pca(s, n_components=5, log1p=True, l2_normalize=True)
    s = ch.tl.cluster_embed(s, base_min_cluster_size=5, n_neighbors=15, random_state=0)
    assert Ck.T_VOXELS in s.tables
    assert Ck.E_CLUSTERS in s.labels
    tdir = Path(tempfile.mkdtemp())
    try:
        p = tdir / "a.zarr"
        ch.io.write_zarr(s, p, overwrite=True)
        s2 = ch.io.read_starmap_zarr(p)
        assert Ck.E_COUNTS in s2.images
    finally:
        shutil.rmtree(tdir, ignore_errors=True)
