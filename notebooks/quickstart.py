# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.2",
# ]
# ///

"""chroma-tools marimo quickstart. If ``mo.md`` is blank: **Run all cells**."""

import marimo

__generated_with = "0.23.3"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    import chroma_tools as ch
    from chroma_tools import _constants as Ck

    return Ck, ch, mo, np, plt


@app.cell
def _():
    from chroma_tools._sdata_attrs import chroma_section

    return (chroma_section,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
    ## Quickstart: annotate a spatial dataset

    This notebook runs a compact, end-to-end pipeline and then helps you *interpret* the results:

    - **EVoC hierarchy** as an interactive treemap (zoomable)
    - **Spatial cluster maps** at selectable EVoC resolutions
    - **Annotation summaries** (persistence, hallmark scores, spatial shift maps)
    """
    )

    mo.md(
        """
    ### Pipeline steps (cached)

    Each step is cached independently with `mo.persistent_cache` — marimo skips the block
    if neither the code nor its upstream variables have changed.

    | Variable | Step |
    |---|---|
    | `sdata_raw` | Load from CSV |
    | `sdata_vox` | Voxelize |
    | `sdata_fg` | Foreground mask |
    | `sdata_pca` | PCA embedding |
    | `sdata_clust` | EVoC clustering |
    | `sdata_scored` | Cell-type scoring (MSigDB GSEA) |
    | `sdata_hm` | Hallmark GSEA |
    | `sdata_patch` | Patch composition + spatial shifts |
    """
    )

    mo.md(
        """
    **Tip:** if this page looks blank, use marimo’s *Run all cells*.
    """
    ).callout(kind="info")
    return


@app.cell
def _(ch, mo):
    with mo.persistent_cache("load"):
        sdata_raw = ch.io.read_starmap("data/cell_assigned_gene_v1.csv")
    return (sdata_raw,)


@app.cell
def _(ch, mo, sdata_raw):
    with mo.persistent_cache("voxelize"):
        sdata_vox = ch.pp.voxelize(sdata_raw, voxel_size=(10, 10, 10))
    return (sdata_vox,)


@app.cell
def _(ch, mo, sdata_vox):
    with mo.persistent_cache("foreground"):
        sdata_fg = ch.tl.foreground(sdata_vox, percentile=25.0)
    return (sdata_fg,)


@app.cell
def _(ch, mo, sdata_fg):
    with mo.persistent_cache("pca"):
        sdata_pca = ch.tl.pca(
            sdata_fg, n_components=8, log1p=True, l2_normalize=True
        )
    return (sdata_pca,)


@app.cell
def _(ch, mo, sdata_pca):
    with mo.persistent_cache("cluster"):
        sdata_clust = ch.tl.cluster_embed(sdata_pca, random_state=0)
    return (sdata_clust,)


@app.cell
def _(ch, mo, sdata_clust):
    with mo.persistent_cache("score_celltypes"):
        sdata_scored = ch.tl.score_celltypes(
            sdata_clust,
            organism="human",
            tissue_type="liver",
            gsea_tmin=2,
            random_state=0,
        )
    return (sdata_scored,)


@app.cell
def _(ch, mo, sdata_scored):
    with mo.persistent_cache("hallmarks"):
        sdata_hm = ch.tl.add_hallmarks(
            sdata_scored, organism="human", gsea_tmin=2, seed=0
        )
    return (sdata_hm,)


@app.cell
def _(ch, sdata_hm):
    sdata_patch = ch.tl.patch_embed(
        sdata_hm, patch_size_zyx=(4, 4, 4), stride_zyx=(4, 4, 4)
    )
    return (sdata_patch,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Results

    The plots below are ordered from *structure* (hierarchy, spatial layout) to *interpretation*
    (persistence, functional scores, shift maps).
    """)
    return


@app.cell
def _(Ck, sdata_patch):
    ad = sdata_patch.tables[Ck.T_VOXELS]
    return (ad,)


@app.cell
def _(hm, hm_names, mo, np):
    var = np.asarray(hm).var(axis=0)
    best = int(np.argmax(var)) if var.size else 0
    hallmark_picker = mo.ui.dropdown(
        options=hm_names,
        value=hm_names[best] if hm_names else None,
        label="Hallmark",
    )
    hallmark_picker
    return (hallmark_picker,)


@app.cell
def _(ad, np):
    hm_raw = ad.obsm["score_gsea_hallmark"]
    hm = np.asarray(hm_raw)
    hm_names = (
        list(hm_raw.columns)
        if hasattr(hm_raw, "columns")
        else [f"HM_{i}" for i in range(hm.shape[1])]
    )
    return hm, hm_names


@app.cell
def _(mo):
    mo.md("""
    ### EVoC hierarchy

    Similar to hierarchical clustering, EVoC automatically determines optimal levels of clustering. The treemap shows how cluster are nested; click on a cluster to zoom in to see its members. Click on the breadcrumb to zoom out.
    """)
    return


@app.cell
def _(ch, sdata_patch):
    ch.pl.evoc(sdata_patch)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Spatial clusters by EVoC level

    Pick a layer to see its cluster IDs projected into the spatial grid.
    """)
    return


@app.cell
def _(ad, mo, np):
    layers = [np.asarray(x) for x in ad.uns["evoc_cluster_layers"]]
    counts = [len([u for u in np.unique(x) if u >= 0]) for x in layers]
    labels = [f"L{i}  n={counts[i]}" for i in range(len(layers))]
    layer_picker = mo.ui.dropdown(
        options=labels, value=labels[0], label="EVoC layer (spatial view)"
    )
    return (layer_picker,)


@app.cell
def _(ad, chroma_section, layer_picker, np, plt, sdata_patch):
    layer_idx = int(str(layer_picker.value).split()[0].lstrip("L"))

    _layers = ad.uns["evoc_cluster_layers"]
    lab = np.asarray(_layers[layer_idx], dtype=np.int32)
    iz = ad.obs["iz"].to_numpy()
    iy = ad.obs["iy"].to_numpy()
    ix = ad.obs["ix"].to_numpy()
    nz, ny, nx = (int(x) for x in chroma_section(sdata_patch)["grid_shape_zyx"])

    vol = np.zeros((nz, ny, nx), dtype=np.int32)
    for t in range(len(lab)):
        v = int(lab[t])
        if v >= 0:
            vol[int(iz[t]), int(iy[t]), int(ix[t])] = v + 1

    p2d = vol.max(axis=0)
    p2d_masked = np.ma.masked_equal(p2d, 0)
    vmax = int(p2d.max()) if p2d.size else 1
    vmax = max(1, vmax)

    fig, ax = plt.subplots(figsize=(6, 5))
    cmap = plt.get_cmap("tab20").copy()
    cmap.set_bad(color="black", alpha=0.0)
    im = ax.imshow(
        p2d_masked,
        cmap=cmap,
        aspect="auto",
        vmin=1,
        vmax=vmax,
        origin="lower",
    )
    ax.set_title(f"EVoC layer {layer_idx} (max z projection)")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
    ### Annotation summaries

    These panels explain *why* a layer is useful and how neighborhoods differ.
    """
    ).callout(kind="neutral")
    return


@app.cell
def _(ad, np, plt):
    ps = np.asarray(ad.uns.get("evoc_persistence_scores", np.array([])))
    _fig, _ax = plt.subplots(figsize=(6, 4))
    if ps.size:
        _ax.barh(np.arange(len(ps)), ps, color="C0")
        _ax.set_xlabel("Persistence score")
        _ax.set_ylabel("Layer")
        _ax.invert_yaxis()
    else:
        _ax.text(
            0.5,
            0.5,
            "No persistence data",
            ha="center",
            va="center",
            transform=_ax.transAxes,
        )
    _ax.set_title("EVoC persistence scores (by layer)")
    _fig.tight_layout()
    return


@app.cell
def _(ad, hallmark_picker, hm, hm_names, np, plt):
    def scatter2d(adata, vals: np.ndarray) -> np.ndarray:
        ix = adata.obs["ix"]
        iy = adata.obs["iy"]
        ny, nx = int(iy.max()) + 1, int(ix.max()) + 1
        img = np.full((ny, nx), np.nan)
        order = np.argsort(vals)
        img[iy[order], ix[order]] = vals[order]
        return img


    hm_idx = hm_names.index(hallmark_picker.value)
    hm_img = scatter2d(ad, hm[:, hm_idx])
    hm_title = (
        hallmark_picker.value.replace("HALLMARK_", "").replace("_", " ").title()
    )

    _fig, _ax = plt.subplots(figsize=(6, 5))
    _im = _ax.imshow(hm_img, cmap="RdBu_r", aspect="auto", origin="lower")
    _ax.set_title(hm_title)
    _ax.axis("off")
    _fig.colorbar(_im, ax=_ax, fraction=0.046)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(ad, chroma_section, sdata_patch):
    from chroma_tools.tl.patches import voxel_to_patch_indices

    gshp = tuple(int(x) for x in chroma_section(sdata_patch)["grid_shape_zyx"])
    fallback_pshape = voxel_to_patch_indices(
        gshp, patch_size_zyx=(4, 4, 4), stride_zyx=(4, 4, 4)
    ).patch_grid_shape_zyx
    pshape = tuple(ad.uns.get("patch_grid_shape_zyx", fallback_pshape))
    shift_ct = ad.uns["patch_shift_celltype"].reshape(pshape).max(axis=0)
    shift_pw = ad.uns["patch_shift_pathway"].reshape(pshape).max(axis=0)
    return shift_ct, shift_pw


@app.cell
def _(plt, shift_ct):
    _fig, _ax = plt.subplots(figsize=(6, 5))
    _im = _ax.imshow(shift_ct, cmap="viridis", aspect="auto", origin="lower")
    _ax.set_title("Shift · cell-type (JSD to neighbors)")
    _ax.axis("off")
    _fig.colorbar(_im, ax=_ax, fraction=0.046)
    _fig
    return


@app.cell
def _(plt, shift_pw):
    _fig, _ax = plt.subplots(figsize=(6, 5))
    _im = _ax.imshow(shift_pw, cmap="plasma", aspect="auto", origin="lower")
    _ax.set_title("Shift · pathway (Euclidean to neighbors)")
    _ax.axis("off")
    _fig.colorbar(_im, ax=_ax, fraction=0.046)
    _fig
    return


if __name__ == "__main__":
    app.run()
