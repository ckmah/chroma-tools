# Clustering/embedding: `cluster_embed` (EVoC)

`cluster_embed` runs EVoC to produce a multi-resolution clustering of voxels, and stores the resulting cluster assignments as “layers”. These layers are reused for annotation: enrichment is computed per layer and one layer is selected for cell-type assignment.

## What it does (conceptual)

EVoC is used here as a fast way to obtain:

- a hierarchy / set of clusterings at different granularities
- cluster labels that act as units for pseudo-bulk enrichment (cell-type and pathway scoring)

Rather than committing to a single resolution up front, `chroma_tools` keeps multiple EVoC layers and decides later which layer best supports annotation.

## When to use it

Use `cluster_embed` when you want:

- cluster labels for exploration
- a set of candidate partitions for gene-set enrichment driven annotation

## Outputs (where results land)

EVoC results are stored on the voxel AnnData in:

- `uns["evoc_cluster_layers"]`: list of integer label vectors, one per layer/resolution

## Notes and pitfalls

- **Noise labels**: layers may include a “noise” label (commonly negative integers). Downstream pseudo-bulk enrichment typically drops these.
- **Resolution mismatch**: layers that are too fine can fragment biology; layers that are too coarse can mix distinct programs.

## Developer notes

The rest of the annotation stack assumes `uns["evoc_cluster_layers"]` exists and that each layer is a length-`n_obs` integer vector. Cell-type scoring (`score_celltypes` / `annotate`) computes GSEA per layer, then selects a layer by a margin-based heuristic (see `celltype-gsea` documentation).

