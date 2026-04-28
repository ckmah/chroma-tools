# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.2",
# ]
# ///

"""Copy of quickstart.py. If ``mo.md`` is blank: **Run all cells**."""

import marimo

__generated_with = "0.23.3"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    from chroma_tools import _constants as Ck
    from chroma_tools.datasets import make_synthetic_starmap
    import chroma_tools as ch

    return mo, ch, plt, Ck, make_synthetic_starmap


@app.cell(hide_code=True)
def _(mo):
    return mo.md(
        r"""
# quickstart

**chroma-tools** — 3D spatial transcriptomics (STARmap-style) on **SpatialData**. This notebook
uses **synthetic** molecules: **Part A** runs voxelize through EVoC stepwise; **Part B** calls
`annotate(..., skip_network_msigdb=True)`.

**Setup:** `uv sync`, then `uv run marimo edit notebooks/quickstart.py`. Real data:
`ch.io.read_starmap` / `read_starmap_zarr`.

**Blank text?** Command palette → **Run all cells**. Close `marimo edit` before external saves, or
use `marimo edit --watch`.
"""
    )


@app.cell(hide_code=True)
def _(mo):
    return mo.md(
        r"""
## Part A — step by step

Voxelize, foreground, PCA, `cluster_embed` (EVoC).
"""
    )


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
    return mo.md(
        r"""
### Voxelize and foreground

`pp.voxelize` builds `images["counts"]`. `tl.foreground` masks tissue into `tables["voxels"]`.
"""
    )


@app.cell
def _(ch, sdata_pts):
    sdata_vox = ch.pp.voxelize(sdata_pts, voxel_size=(1.0, 1.0, 1.0))
    sdata_fg = ch.tl.foreground(sdata_vox, percentile=8.0)
    sdata_pca = ch.tl.pca(sdata_fg, n_components=8, log1p=True, l2_normalize=True)
    sdata_evoc = ch.tl.cluster_embed(
        sdata_pca,
        random_state=0,
        base_min_cluster_size=5,
        n_neighbors=10,
        n_epochs=30,
    )
    return (sdata_evoc,)


@app.cell
def _(mo, Ck, sdata_evoc):
    vox = sdata_evoc.tables[Ck.T_VOXELS]
    return mo.md(
        f"**Part A:** {vox.n_obs} voxels, `obsm`: {', '.join(sorted(vox.obsm.keys()))}"
    )


@app.cell(hide_code=True)
def _(mo):
    return mo.md(
        r"""
## Part B — `annotate` (MSigDB skipped)

`ch.tl.annotate` chains enrichment and patches. `skip_network_msigdb=True` is for offline/demo.
"""
    )


@app.cell
def _(ch, make_synthetic_starmap):
    s_annot = ch.tl.annotate(
        ch.io.from_molecules_dataframe(
            make_synthetic_starmap(
                n_molecules=4000,
                n_genes=24,
                n_cells=5,
                volume=(5, 24, 24),
                seed=3,
            ),
            feature_key="gene",
        ),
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
    return (s_annot,)


@app.cell
def _(mo, Ck, s_annot):
    t = s_annot.tables[Ck.T_VOXELS]
    p = "patch_shift_celltype" in t.uns
    return mo.md(f"**Part B:** patch shifts in `uns`: {p}")


if __name__ == "__main__":
    app.run()
