# Spatial shift metrics: composition and pathway

Spatial shift metrics quantify how different each patch is from its immediate neighbors. They are designed as simple, local “contrast” scores: higher means a patch differs more from adjacent patches.

## What it does (conceptual)

1. Build a 6-neighbor adjacency graph over the patch grid (axis-aligned neighbors in z, y, x).
2. For each patch, compare its summary vector to each neighbor’s summary vector.
3. Aggregate neighbor-to-neighbor differences (mean by default) into a single shift value per patch.

Two shift scores are computed:

- **Composition shift**: compares patch cell-type composition vectors.
- **Pathway shift**: compares patch hallmark mean vectors.

## Outputs (where results land)

On the voxel AnnData (`sdata.tables["voxels"]`), in `uns`:

- `uns["patch_shift_celltype"]`: one value per patch
- `uns["patch_shift_pathway"]`: one value per patch

## Notes and pitfalls

- **Boundary effects**: patches at edges have fewer neighbors; their shift is computed over the available neighbors.
- **Interpretation**: a high shift score means “unusual relative to neighbors”, not “biologically important”. Use it to locate transitions and then inspect the underlying compositions/pathways.

## Developer notes

The implementation in `chroma_tools.tl.spatial_shift` uses:

- 6-neighbor adjacency on row-major patch ids (`patch_adjacency_six`).
- **Composition shift**: Jensen–Shannon divergence \(base=2\) between composition distributions, aggregated across neighbors (`patch_shift_composition`).
- **Pathway shift**: Euclidean distance between z-scored pathway vectors, aggregated across neighbors (`patch_shift_pathway`). Z-scoring is computed globally across patches per pathway to normalize scales before distance.

