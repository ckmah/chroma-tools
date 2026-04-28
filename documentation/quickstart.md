# Quickstart

Import the package as `ch`:

```python
import chroma_tools as ch
```

## Load data

Use I/O helpers to build or read a `spatialdata.SpatialData` object (molecule table or Zarr):

```python
sdata = ch.io.read_starmap("path/to/data")
# or ch.io.read_starmap_zarr("path/to/store.zarr")
```

## Core pipeline (step by step)

The usual order is: voxelize, foreground mask and voxels table, PCA, EVoC embedding/clustering, then optional downstream analysis (cell-type scoring, hallmarks, patches).

```python
sdata = ch.pp.voxelize(sdata, voxel_size=(2.0, 5.0, 5.0))  # microns Z, Y, X
sdata = ch.tl.foreground(sdata, percentile=25.0)
sdata = ch.tl.pca(sdata, n_components=30, log1p=True, l2_normalize=True)
sdata = ch.tl.cluster_embed(sdata, random_state=0)
```

After `foreground`, voxel features live in `sdata.tables["voxels"]` with spatial coordinates in `obsm["spatial_3d"]`. EVoC writes cluster layer assignments under `adata.uns["evoc_cluster_layers"]`.

## One-shot annotation pipeline

`ch.tl.annotate` runs voxelize through EVoC, then MSigDB C8/M8 (tissue-filtered) GSEA via decoupler, hallmark GSEA, patch composition and spatial shift metrics:

```python
sdata = ch.tl.annotate(
    sdata,
    organism="mouse",
    tissue_type="Brain",
    voxel_size=(2.0, 5.0, 5.0),
    skip_network_msigdb=False,
)
```

Parameters `organism` (`"human"` or `"mouse"`) and `tissue_type` select the MSigDB cell-type gene sets. For fast tests, CI, or offline runs without downloading MSigDB, set `skip_network_msigdb=True` (uses a tiny placeholder network and skips real hallmark enrichment).

Optional knobs include `foreground_percentile`, `pca_n_components`, `patch_size_zyx`, `stride_zyx`, and `gsea_tmin`. See `ch.tl.annotate` in the [API](api.md).

## Synthetic data

For benchmarks or smoke tests:

```python
from chroma_tools.datasets import make_synthetic_starmap

sdata = make_synthetic_starmap(...)
```

## Plotting

Use `ch.pl` for quick Matplotlib and napari-oriented visualization of volumes and cluster labels. Plotting of UMAP has been removed; if you compute external embeddings, plot them in your analysis environment.