# Foreground selection: `foreground`

The `foreground` step selects voxels that are likely to be “tissue” rather than empty background. This reduces downstream compute and avoids letting empty space dominate the representation.

## What it does (conceptual)

Foregrounding is a **brightness threshold** on per-voxel total counts (sum over genes). Voxels below the threshold are treated as background and typically excluded from the voxel table used for PCA, clustering, and enrichment.

## When to use it

Use `foreground` any time you voxelize a large volume that contains substantial empty space. If you already have a curated mask or preselected voxels, you can skip or replace this step.

## Key parameter (practical meaning)

- `percentile`: the threshold is chosen using a percentile over the distribution of positive voxels. Higher percentile means a stricter mask (fewer voxels kept).

## Best-practice tuning

- **How to interpret `percentile`**: the percentile is computed over **positive** voxels. Increasing it makes the mask stricter (fewer rows in `tables["voxels"]`).
- **Debug quickly**: if downstream steps feel slow or noisy, adjust `percentile` before changing PCA or clustering.

## Outputs (where results land)

The main outputs are:

- A foreground label layer (commonly under `sdata.labels["foreground"]`).
- A voxel table (`sdata.tables["voxels"]`) whose rows correspond to the voxels selected for analysis.

## Notes and pitfalls

- **Over-thresholding**: if `percentile` is too high, you may keep only a sparse halo of the brightest voxels and lose structure.
- **Under-thresholding**: if `percentile` is too low, background voxels inflate dataset size and can wash out signal.

## Developer notes

Internally, this step is intentionally simple: it computes a per-voxel scalar (total counts) and thresholds it. The rest of the pipeline assumes that the voxel table contains the analysis population, so foregrounding is also the point at which dataset size is controlled most directly.

