# Linear embedding: `pca`

`pca` compresses the voxel-by-gene matrix into a low-dimensional representation that is efficient for downstream analysis.

## What it does (conceptual)

Principal component analysis (PCA) finds orthogonal directions that explain variance in the voxel feature space. In `chroma_tools`, PCA is typically applied after a simple normalization transform (e.g., `log1p`) and optional L2 normalization, producing an `X_pca` embedding.

## When to use it

Use PCA as the default “workhorse” representation when you want a compact continuous embedding of voxels.

## Outputs (where results land)

The PCA coordinates are stored on the voxels AnnData as:

- `obsm["X_pca"]`

## Notes and pitfalls

- **Component count**: too few components can under-represent rare structure; too many can add noise and slow downstream steps.
- **Transform choices**: the effect of `log1p` and L2 normalization is dataset-dependent; treat them as part of the representation design.

## Developer notes

Downstream steps often treat `obsm["X_pca"]` as the default compact representation. If you substitute another representation, ensure downstream steps consistently use the same embedding to avoid mixing incompatible state.

