# chroma-tools

3D STARmap-style spatial transcriptomics on [SpatialData](https://github.com/scverse/spatialdata): `io` (read/write), `pp` (preprocess), `tl` (tools), plus `datasets`. Import as `chroma_tools`.

## Setup (uv)

```powershell
Set-Location /path/to/chroma-tools
uv sync --group dev
# optional: uv sync --group dev --extra napari
```

## Quickstart

```powershell
uv run python scripts/run_dataset.py
```

This runs the full pipeline on `data/cell_assigned_gene_v1.csv` and writes `outputs/starmap_sample.zarr` and `outputs/diagnostics.png` (rasters are not sidecar-saved for large volumes; see [docs/workflow.md](docs/workflow.md)). For a faster coarser pass, set `CHROMA_COARSE=1` (e.g. `$env:CHROMA_COARSE="1"; uv run python scripts/run_dataset.py` in PowerShell). Full-fine voxels and millions of foreground voxels can take a long time for neighbors, Leiden clustering, and UMAP.

Below, `ch` stands for `import chroma_tools as ch`. The pipeline runs top to bottom. After `ch.tl.cluster_embed()`, zarr export and external visualization are optional.

```text
                    ┌─────────────────────────────┐
                    │ Input                       │
                    │ STARmap CSV                 │  Molecule table (genes, xyz, optional cell id)
                    └──────────────┬──────────────┘
                                   ▼
                    ┌─────────────────────────────┐
                    │ Read STARmap                │
                    │ ch.io.read_starmap()        │  SpatialData points + 3D grid metadata
                    └──────────────┬──────────────┘
                                   ▼
                    ┌─────────────────────────────┐
                    │ Filter genes                │
                    │ ch.pp.filter_genes()        │  Remove sparse or unwanted genes from points
                    └──────────────┬──────────────┘
                                   ▼
                    ┌─────────────────────────────┐
                    │ Voxelize                    │
                    │ ch.pp.voxelize()            │  Bin transcripts into 3D gene count rasters
                    └──────────────┬──────────────┘
                                   ▼
                    ┌─────────────────────────────┐
                    │ Gaussian KDE                │
                    │ ch.tl.kde()                 │  Smooth counts with separable Gaussian KDE
                    └──────────────┬──────────────┘
                                   ▼
                    ┌─────────────────────────────┐
                    │ Foreground mask             │
                    │ ch.tl.foreground()          │  Threshold KDE into tissue mask + voxel table
                    └──────────────┬──────────────┘
                                   ▼
                    ┌─────────────────────────────┐
                    │ PCA                         │
                    │ ch.tl.pca()                 │  PCA on foreground voxel gene matrix
                    └──────────────┬──────────────┘
                                   ▼
                    ┌─────────────────────────────┐
                    │ EVoC clustering             │
                    │ ch.tl.cluster_embed()       │  Multi-resolution clusters + 3D cluster labels
                    └──────────────┬──────────────┘
                                   │
                         ╭─────────┴─────────╮
                         ▼                   ▼
              ┌────────────────────┐ ┌────────────────────┐
              │ Write Zarr         │ │ Visualize          │  Persist zarr + tables (+ optional npz)
              │ ch.io.write_zarr() │ │ your tooling       │  e.g. napari / matplotlib / scanpy
              └────────────────────┘ └────────────────────┘
```

## Docs

- [docs/workflow.md](docs/workflow.md) -- parameters, zarr, commands
- [docs/concept.md](docs/concept.md) -- design and tradeoffs

## License

MIT
