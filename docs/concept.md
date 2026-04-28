# Architecture: chroma-tools

## Goals

- Represent 3D STARmap-style molecules and derived voxel features in a single `spatialdata.SpatialData` object: transcripts as points, count and KDE volumes as 3D images, segmentation-like masks as 3D labels, and a `scanpy`-friendly `AnnData` table of foreground voxels.
- Stay aligned with the scverse stack (SpatialData, AnnData, scanpy) so downstream analysis remains familiar.

## Data model

- **points["transcripts"]** — Molecules: Dask `PointsModel` table; gene column and coordinates `x, y, z` (um).
- **images["counts"]** — Voxelized UMI counts, dimensions `(c, z, y, x)`; binning uses `np.floor` on physical coordinates with an origin so negative positions bin correctly.
- **images["kde"]** — Per-channel separable 3D Gaussian smoothing of `counts` (per-axis sigma from bandwidth and `voxel_size`).
- **labels["foreground"]** — Instance id per above-threshold voxel; **tables["voxels"]** — One row per foreground voxel with `X` = KDE (genes), `obsm['spatial_3d']`, and `obs` with grid indices. Linked with standard TableModel metadata.
- **labels["clusters"]** — EVoC cluster id (offset so 0 is background; noise is 0) scattered back to the voxel grid for spatial views.

## Tradeoffs

- **Voxelization** coarsens expression to a grid: fast and memory-predictable for dense 3D embedding, at the cost of single-molecule resolution after binning.
- **KDE and PCA** on foreground voxels scale with the number of foreground voxels, not the original molecule count. Use coarser voxels to limit `N` before embedding.
- **Dask and spatialdata** — Dask 2024+ query-planning uses expression-backed DataFrames without the legacy `attrs` attribute that `PointsModel` needs; `chroma_tools` applies a small compatibility patch so Dask `FrameBase` instances expose a mutable `attrs` dict. Root `SpatialData` metadata is handled via `chroma_tools._sdata_attrs` where the spatialdata version does not expose `SpatialData.attrs`.

## Diagrams (static)

- `docs/pipeline.svg` — high-level data flow
- `docs/applications.svg` — application context (from prior project; adapt as needed)

For an executable overview, use the mermaid diagram in `workflow.md`.