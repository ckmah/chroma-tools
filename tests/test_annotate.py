from __future__ import annotations

import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets import make_synthetic_starmap


def test_annotate_skip_network_smoke():
    df = make_synthetic_starmap(
        n_molecules=4000, n_genes=24, n_cells=5, volume=(5, 24, 24), seed=3
    )
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    s = ch.tl.annotate(
        s,
        organism="human",
        tissue_type="blood",
        voxel_size=(1.0, 1.0, 1.0),
        foreground_percentile=8.0,
        pca_n_components=8,
        patch_size_zyx=(2, 2, 2),
        stride_zyx=(2, 2, 2),
        gsea_tmin=2,
        random_state=0,
        skip_network_msigdb=True,
    )
    ad = s.tables[Ck.T_VOXELS]
    assert "celltype_pred" in ad.obs
    assert "score_gsea_hallmark" in ad.obsm
    assert "patch_shift_celltype" in ad.uns
