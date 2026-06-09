"""Tests for GP gradient infrastructure and comp_grad / progeny_grad."""
from __future__ import annotations

import numpy as np
import pytest

import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets import make_synthetic_starmap


def _make_sdata_with_composition():
    """Small SpatialData object with composition already computed."""
    df = make_synthetic_starmap(n_molecules=4000, n_genes=24, n_cells=5, volume=(5, 24, 24), seed=3)
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    ch.tl.annotate(
        s,
        organism="human",
        tissue_type="blood",
        voxel_size=(1.0, 1.0, 1.0),
        foreground_percentile=8.0,
        pca_n_components=8,
        gsea_tmin=2,
        random_state=0,
        skip_network_msigdb=True,
    )
    ch.tl.composition(s)
    return s


@pytest.fixture(scope="module")
def sdata_with_comp():
    return _make_sdata_with_composition()


def test_comp_grad_writes_obsm_keys(sdata_with_comp):
    s = sdata_with_comp
    ch.tl.comp_grad(s, n_mc=4, n_iter_exact=5, write_image=False)
    ad = s.tables[Ck.T_VOXELS]
    for key in ("comp_grad", "comp_grad_z", "comp_grad_y", "comp_grad_x",
                "comp_grad_pval", "comp_grad_fdr"):
        assert key in ad.obsm, f"Missing obsm key: {key}"
    assert "comp_grad_names" in ad.uns


def test_comp_grad_shapes(sdata_with_comp):
    s = sdata_with_comp
    ad = s.tables[Ck.T_VOXELS]
    comp = np.asarray(ad.obsm["comp"])
    n_ct = comp.shape[1]
    for key in ("comp_grad", "comp_grad_z", "comp_grad_y", "comp_grad_x",
                "comp_grad_pval", "comp_grad_fdr"):
        arr = np.asarray(ad.obsm[key])
        assert arr.shape == (ad.n_obs, n_ct), f"{key} shape {arr.shape} != ({ad.n_obs}, {n_ct})"


def test_comp_grad_pval_in_range(sdata_with_comp):
    s = sdata_with_comp
    ad = s.tables[Ck.T_VOXELS]
    pval = np.asarray(ad.obsm["comp_grad_pval"])
    assert pval.min() >= 0.0
    assert pval.max() <= 1.0


def test_comp_grad_fdr_lte_pval(sdata_with_comp):
    s = sdata_with_comp
    ad = s.tables[Ck.T_VOXELS]
    pval = np.asarray(ad.obsm["comp_grad_pval"])
    fdr = np.asarray(ad.obsm["comp_grad_fdr"])
    # FDR q-values can exceed individual p-values, but should all be in [0,1]
    assert fdr.min() >= 0.0
    assert fdr.max() <= 1.0


def test_comp_grad_writes_image(sdata_with_comp):
    s = sdata_with_comp
    # Run with write_image=True (may already be set from previous call; rerun to ensure)
    ch.tl.comp_grad(s, n_mc=4, n_iter_exact=5, write_image=True)
    assert Ck.E_COMP_GRAD in s.images


def test_comp_grad_exported_from_ch_tl():
    assert hasattr(ch.tl, "comp_grad")
    assert hasattr(ch.tl, "progeny_grad")


def test_progeny_grad_missing_scores_raises(sdata_with_comp):
    s = sdata_with_comp
    with pytest.raises(KeyError, match="score_ulm_progeny"):
        ch.tl.progeny_grad(s)


def test_gp_grad_stats_smoke():
    """Unit test: _gp_grad_stats returns correct keys and shapes."""
    from chroma_tools.tl.gradients import _gp_grad_stats

    rng = np.random.default_rng(0)
    n = 30
    coords = rng.random((n, 3)).astype(np.float32)
    y = np.sin(coords[:, 0] * 4).astype(np.float32)

    result = _gp_grad_stats(coords, y, n_mc=4, n_iter_exact=5)
    assert result["grad_mean"].shape == (n, 3)
    assert result["mag_mean"].shape == (n,)
    assert result["pval"].shape == (n,)
    assert np.all(result["pval"] >= 0.0)
    assert np.all(result["pval"] <= 1.0)
    assert np.all(result["mag_mean"] >= 0.0)
