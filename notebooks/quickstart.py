# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.2",
# ]
# ///

"""chroma-tools marimo quickstart. If ``mo.md`` is blank: **Run all cells**."""

import marimo

__generated_with = "0.23.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import importlib, sys
    for _k in [k for k in sys.modules if k.startswith("chroma_tools")]:
        del sys.modules[_k]

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path

    import chroma_tools as ch
    from chroma_tools import _constants as Ck
    from chroma_tools._sdata_attrs import chroma_section
    import spatialdata as sd


    return Path, ch, chroma_section, mo, plt


@app.cell
def _(Path, ch):
    _data = Path("~/chroma/data/half_brain_100um_3_2026/cell_assigned_gene_v1.csv").expanduser()
    _voxel_um = (20, 50, 50)

    sdata = ch.io.read_starmap(_data)
    ch.pp.voxelize(sdata, voxel_size=_voxel_um)
    ch.tl.foreground(sdata, percentile=25.0)
    ch.tl.pca(sdata)
    ch.tl.evoc(sdata, random_state=0)
    ch.tl.celltypes(
        sdata,
        organism="mouse",
        tissue_type="brain",
        gsea_tmin=2,
        random_state=0,
    )
    ch.tl.progeny(sdata, organism="mouse", gsea_tmin=2)
    ch.tl.composition(sdata, kernel_size_zyx=(5, 5, 5))
    ch.tl.comp_grad(sdata)
    ch.tl.progeny_grad(sdata)
    return (sdata,)


@app.cell
def _(mo):
    mo.md("""
    ### Matplotlib slices (fixed **Z**)

    Use the **Z slice** slider, pathway dropdown, and cell-type dropdown below.
    Napari **view** with gradient arrow layers is in the final cell.
    """)
    return


@app.cell
def _(chroma_section, mo, sdata):
    u = chroma_section(sdata)
    _nz = int(u["grid_shape_zyx"][0])
    z_slider = mo.ui.slider(
        start=0,
        stop=max(0, _nz - 1),
        step=1,
        value=0,
        label="Z slice",
        show_value=True,
    )
    z_slider
    return (z_slider,)


@app.cell
def _(mo, sdata):
    _pathway_names = sdata.tables["voxels"].uns.get("progeny_pathway_names", ["EGFR"])
    pathway_dropdown = mo.ui.dropdown(_pathway_names, value=_pathway_names[0])
    pathway_dropdown
    return (pathway_dropdown,)


@app.cell(hide_code=True)
def _(mo, sdata):
    _celltype_names = sdata.tables["voxels"].uns.get("comp_celltypes", ["cell_type_0"])
    celltype_dropdown = mo.ui.dropdown(_celltype_names, value=_celltype_names[0])
    celltype_dropdown
    return (celltype_dropdown,)


@app.cell
def _(celltype_dropdown, ch, pathway_dropdown, plt, sdata, z_slider):
    fig, axs = plt.subplots(2, 3, figsize=(18, 9))
    _z = int(z_slider.value)
    _pw = str(pathway_dropdown.value)
    _ct = str(celltype_dropdown.value)

    ch.pl.pca(sdata, z=_z, ax=axs[0, 0])
    ch.pl.evoc(sdata, z=_z, ax=axs[0, 1])
    ch.pl.celltypes(sdata, z=_z, ax=axs[0, 2])

    ch.pl.progeny_grad(sdata, z=_z, pathway=_pw, ax=axs[1, 0])

    ch.pl.gradient_quiver(
        sdata, z=_z,
        channel=_ct,
        grad_key="comp_grad",
        fdr_threshold=0.05,
        subsample=2,
        ax=axs[1, 1],
    )

    ch.pl.gradient_significance(
        sdata, z=_z,
        channel=_pw,
        grad_key="progeny_grad",
        fdr_threshold=0.05,
        ax=axs[1, 2],
    )

    fig.tight_layout()
    fig
    return


@app.cell
def _(sdata):
    sdata.write("test.zarr/", overwrite=True)
    return


@app.cell
def _(ch, sdata):
    viewer = ch.pl.view(sdata, gradient_vectors=True, fdr_threshold=0.05)
    viewer
    return


if __name__ == "__main__":
    app.run()
