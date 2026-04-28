# Patch summaries: composition + pathway means

Patch summaries aggregate voxel-level annotations into a coarser 3D grid of “patches”. This is useful when you care about tissue-scale organization rather than voxel-scale detail.

## What it does (conceptual)

Given:

- a per-voxel predicted label (`obs["celltype_pred"]`)
- a per-voxel pathway score vector (`obsm["score_gsea_hallmark"]`)

patch embedding computes:

- **Patch composition**: per-patch fractions over the label categories (cell-type composition).
- **Patch pathway mean**: per-patch mean of the hallmark score vectors.

## When to use it

Use patches when:

- you want to compare neighborhoods at a biologically meaningful spatial scale
- voxel-level labels are noisy but stabilize when aggregated
- you want inputs for spatial “shift” metrics

## Key parameters (practical meaning)

- `patch_size_zyx`: the size of a patch in voxel grid units.
- `stride_zyx`: how far the patch window moves between patches. Equal to size gives non-overlapping patches; smaller yields overlapping patches.

## Outputs (where results land)

On the voxel AnnData (`sdata.tables["voxels"]`), in `uns`:

- `uns["patch_composition"]`: patch-by-category matrix (rows are patches)
- `uns["patch_hallmark_mean"]`: patch-by-hallmark matrix
- `uns["patch_grid_shape_zyx"]`: patch grid shape

## Notes and pitfalls

- **Scale choice**: patch size should roughly match the spatial scale of structures you want to summarize. Too small is noisy; too large washes out boundaries.
- **Overlapping patches**: overlapping (`stride < size`) smooths summaries but increases patch count and compute.

## Best-practice tuning

- **Non-overlapping baseline**: `patch_size_zyx=(4,4,4)` and `stride_zyx=(4,4,4)` yields non-overlapping patches and is a good first pass.
- **Overlapping smoothing**: if voxel-level labels are noisy, try `stride_zyx < patch_size_zyx` to smooth patch summaries (at higher cost).

## Developer notes

Patches are computed over the voxel grid indices (`iz`, `iy`, `ix`) using a deterministic mapping from voxel grid coordinates to patch id. Composition is derived from categorical observations; pathway means are computed as an average over `obsm` rows assigned to each patch.

