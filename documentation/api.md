# API reference

Public entry points are grouped like Scanpy: **`io`**, **`pp`**, **`tl`**, **`pl`**, plus **`datasets`**.

```python
import chroma_tools as ch
```

## `chroma_tools.io`

| Function | Description |
| -------- | ----------- |
| `read_starmap` | Load STARmap-style data into `SpatialData`. |
| `read_starmap_zarr` | Read from a Zarr store. |
| `write_zarr` | Persist `SpatialData` to Zarr. |
| `from_molecules_dataframe` | Build `SpatialData` from a molecules table. |

## `chroma_tools.pp` (preprocessing)

| Function | Description |
| -------- | ----------- |
| `voxelize` | Aggregate molecules into `images["counts"]` and chroma metadata (`grid_shape_zyx`, etc.). |
| `filter_genes` | Gene-level filtering helpers for spatial features. |

## `chroma_tools.tl` (tools)

| Function | Description |
| -------- | ----------- |
| `foreground` | Total-count threshold, `labels["foreground"]`, and `tables["voxels"]` with counts or log1p features. |
| `pca` | PCA on voxel matrix; stores `obsm["X_pca"]`. |
| `cluster_embed` | EVoC clustering / embedding; cluster layers in `uns["evoc_cluster_layers"]`. |
| `annotate` | Full pipeline: voxelize (optional), foreground, PCA, EVoC, MSigDB/decoupler ULM (optional), patches, shift metrics. |

For narrative explanations of these algorithms (end-user + developer notes), see the [User Guide](user-guide/index.md).

### Advanced / internal modules

These are not re-exported on `ch.tl` but are stable enough for custom workflows:

- `chroma_tools.tl.signature` — MSigDB nets, per-layer ULM, hallmark enrichment, cell-type assignment helpers.
- `chroma_tools.tl.patches` — Patch grid indices, composition from observations, mean `obsm` over patches.
- `chroma_tools.tl.spatial_shift` — Patch adjacency and shift scores for composition and pathways.

## `chroma_tools.pl` (plotting)

| Function | Description |
| -------- | ----------- |
| `projection` | 2D projection (max/sum/mean) of a 3D image or labels volume. |
| `imslice` | Axis-aligned slice view of a 3D image or labels volume. |
| `evoc` | Interactive treemap view of `uns["evoc_cluster_layers"]`. |
| `evoc_layer_maxproj` | Max-projection of a chosen EVoC layer onto the 3D grid. |
| `view` | Vizarr (WebGL) viewer: stacks clusters, cell-type labels, hallmarks, patch composition/shift, pathway-shift volumes in one widget. |
| `napari_view` | Napari window for raw `images` / `labels` (optional `napari` extra). |

## `chroma_tools.datasets`

Synthetic data and benchmark presets: `make_synthetic_starmap`, `get_benchmark_preset`, `BENCHMARK_PRESETS`, `benchmark_synthetic_and_pipeline_kwargs`, and `benchmark_reference`.

## Constants

Internal table and element keys (e.g. voxels table name, counts image key) live in `chroma_tools._constants`. Prefer public APIs where possible so keys stay consistent.
