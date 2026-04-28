# chroma-tools workflow

## Input: STARmap CSV

Expected columns include (physical coordinates in micrometers by default):

`FOV`, `Gene`, `Z_pixels`, `Y_pixels`, `X_pixels`, `cell_id`, `Z_um`, `Y_um`, `X_um`, `ROI` (or your own; map them with `coord_cols` in `chroma_tools.io.read_starmap`).

`read_starmap` keeps extra columns on the Dask point table for later QC. Other formats: reshape to a long table with `x, y, z, gene` and `chroma_tools.io.from_molecules_dataframe` for in-memory or small data.

## Pipeline (overview)

```mermaid
flowchart TD
    CSV[starmap csv] -->|io.read_starmap| Points[points transcripts]
    Points -->|pp.filter_genes| Points
    Points -->|pp.voxelize| Counts[images counts c z y x]
    Counts -->|tl.kde| Kde[images kde]
    Kde -->|tl.foreground| FG[labels foreground + tables voxels]
    FG -->|tl.pca| Tbl[tables voxels X_pca]
    Tbl -->|tl.cluster_embed| Cls[labels clusters and obs evoc]
    Cls -->|io.write_zarr| Zarr[zarr + optional npz rasters]
```



## Parameters (high level)


| Step                                                       | What to tune                                                                                                                                         |
| ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `voxel_size` (zyx, um)                                     | Resolves tradeoff: smaller voxels more detail and memory; `memory_bytes ~ n_genes * Nz * Ny * Nx * 4` per float32 array (counts, KDE) plus overhead. |
| `tl.kde` bandwidth                                         | Wider than voxel spacing; compare to feature scale (e.g. cell or nuclear radius) in the same unit (`um` with default CSV columns).                   |
| `tl.foreground` percentile                                 | On positive KDE voxels; lower percentile keeps more voxels, higher is stricter signal.                                                               |
| `tl.pca` / `tl.cluster_embed`                              | PCA on the voxel table (`tables['voxels']`), then EVoC clustering on `obsm['X_pca']` (or another embedding).                                         |


## Zarr and rasters

- `chroma_tools.io.write_zarr` writes the SpatialData zarr with points and tables. Large 3D image and label layers are not always stored in the zarr: when total raster bytes is below a threshold, a sidecar `*_rasters.npz` stores dense arrays and channel names so `read_starmap_zarr` can restore `images` / `labels`. For full-volume runs, set `save_rasters=False` and keep analysis in one session, or re-run the raster steps after loading.
- `SpatialData` in current spatialdata has no top-level `attrs` argument; `chroma_tools` stores a `chroma` metadata bag via a compatible path (`_sdata_attrs` helper). It is not automatically serialized in `write_zarr` unless a future spatialdata version adds root `attrs` persistence.

## Extending

Add a new `chroma_tools.tl` function: accept `sdata: SpatialData` first, read/write only standard element names (`_constants.py`), and update `chroma` metadata with `chroma_tools._sdata_attrs.merge_chroma` when needed.

## Commands

```powershell
cd <repo>
uv sync --group dev
uv run pytest -q
uv run python scripts/run_dataset.py
```

See `concept.md` for design background.