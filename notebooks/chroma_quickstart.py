# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.2",
# ]
# ///

"""chroma-tools synthetic-data quickstart. If ``mo.md`` is blank: **Run all cells**."""

import marimo

__generated_with = "0.23.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    from chroma_tools import _constants as Ck
    from chroma_tools.datasets import make_synthetic_starmap
    import chroma_tools as ch

    return Ck, ch, make_synthetic_starmap, mo, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # chroma-tools quickstart (synthetic data)

    **chroma-tools** — 3D spatial transcriptomics (STARmap-style) on **SpatialData**. This notebook
    uses **synthetic** molecules to demo the full pipeline including:

    - Voxelization, foreground masking, PCA, EVoC clustering
    - Cell-type annotation (MSigDB skipped for offline demo)
    - PROGENy pathway activity scoring + GP gradient vectors
    - Composition GP gradient vectors
    - Visualizations: gradient quiver plots and significance maps

    **Setup:** `uv sync`, then `uv run marimo edit notebooks/chroma_quickstart.py`.
    Real data: `ch.io.read_starmap` / `read_starmap_zarr`.

    **Blank text?** Command palette → **Run all cells**.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Part A — step by step

    Voxelize, foreground, PCA, EVoC.
    """)
    return


@app.cell
def _(ch, make_synthetic_starmap):
    sdata_pts = ch.io.from_molecules_dataframe(
        make_synthetic_starmap(
            n_molecules=4000,
            n_genes=24,
            n_cells=5,
            volume=(5, 24, 24),
            seed=3,
        ),
        feature_key="gene",
    )
    return (sdata_pts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Voxelize → foreground → PCA → EVoC clustering
    """)
    return


@app.cell
def _(ch, sdata_pts):
    ch.pp.voxelize(sdata_pts, voxel_size=(1.0, 1.0, 1.0))
    ch.tl.foreground(sdata_pts, percentile=8.0)
    ch.tl.pca(sdata_pts, n_components=8, log1p=True, l2_normalize=True)
    ch.tl.evoc(sdata_pts, random_state=0)
    sdata_step = sdata_pts
    return (sdata_step,)


@app.cell
def _(Ck, sdata_step):
    vox = sdata_step.tables[Ck.T_VOXELS]
    print(f"Voxels: {vox.n_obs}, Genes: {vox.n_vars}, EVoC layers: {len(vox.uns.get('evoc_cluster_layers', []))}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Part B — `annotate` (one-call pipeline, MSigDB skipped)

    `ch.tl.annotate` chains voxelize → foreground → PCA → EVoC → cell-type ULM.
    `skip_network_msigdb=True` is for offline/demo — uses a dummy network.
    """)
    return


@app.cell
def _(ch, make_synthetic_starmap):
    s = ch.io.from_molecules_dataframe(
        make_synthetic_starmap(
            n_molecules=4000,
            n_genes=24,
            n_cells=5,
            volume=(5, 24, 24),
            seed=3,
        ),
        feature_key="gene",
    )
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
    return (s,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Part C — Composition + GP gradient vectors

    `tl.composition` estimates local cell-type proportions around each voxel.
    `tl.comp_grad` fits a GP to each cell-type composition field and computes
    spatial gradient vectors with statistical significance (p-values + BH FDR).
    """)
    return


@app.cell
def _(Ck, ch, s):
    ch.tl.composition(s, kernel_size_zyx=(3, 3, 3))
    ch.tl.comp_grad(s, n_mc=16, n_iter_exact=50)

    ad = s.tables[Ck.T_VOXELS]
    ct_names = ad.uns.get("comp_grad_names", [])
    n_sig = (ad.obsm["comp_grad_fdr"] < 0.05).sum()
    print(f"Cell types: {ct_names}")
    print(f"Significant gradient voxels (FDR<0.05): {n_sig} / {ad.n_obs * len(ct_names)}")
    return (ad,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Part D — Visualization: gradient quiver + significance maps
    """)
    return


@app.cell
def _(Ck, ad, ch, plt, s):
    import numpy as np

    _ct_names = ad.uns.get("comp_grad_names", ["unknown"])
    _ct = _ct_names[0]
    _z = int(ad.obs["iz"].max() // 2)

    fig_grad, axs_grad = plt.subplots(1, 2, figsize=(12, 5))

    ch.pl.gradient_quiver(
        s, _z,
        channel=_ct,
        grad_key="comp_grad",
        fdr_threshold=0.05,
        subsample=1,
        ax=axs_grad[0],
    )

    ch.pl.gradient_significance(
        s, _z,
        channel=_ct,
        grad_key="comp_grad",
        fdr_threshold=0.05,
        ax=axs_grad[1],
    )

    fig_grad.suptitle(f"Composition gradient — {_ct} at z={_z}", fontsize=12)
    fig_grad.tight_layout()
    fig_grad
    return


if __name__ == "__main__":
    app.run()
