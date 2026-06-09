# Full pipeline: `annotate`

`chroma_tools.tl.annotate` is the one-shot convenience pipeline for a common workflow: build voxels, keep the foreground, compute a representation, cluster/label it, optionally score biology with MSigDB/decoupler, and summarize patches.

## What it does (conceptual)

At a high level, `annotate` turns a 3D molecules table into:

- A voxel table (`sdata.tables["voxels"]`) containing per-voxel gene features and per-voxel metadata (grid indices, cluster labels, predicted cell type).
- Optional enrichment scores stored in `obsm` (cell-type and hallmark ULM score matrices).
- Patch-level summaries and “shift” metrics stored in `uns`.

## When to use it

Use `annotate` when you want a sensible default pipeline with minimal wiring. Use individual steps when you need full control (e.g., custom masking, alternative embeddings, or different gene-set resources).

## Key parameters (practical meaning)

- `run_voxelize`: if `True`, runs `ch.pp.voxelize` first; if `False`, assumes voxels/counts already exist.
- `foreground_percentile`: controls how strict the foreground mask is. Higher keeps fewer (brighter) voxels.
- `pca_n_components`: dimensionality of the PCA representation used downstream.
- `patch_size_zyx`, `stride_zyx`: define the patch grid used for patch summaries; stride smaller than patch size yields overlapping patches.
- `gsea_tmin`: minimum gene-set size for decoupler network pruning (`tmin`).
- `skip_network_msigdb`: disables real MSigDB-based annotation and uses a tiny placeholder net; intended for fast tests or air-gapped environments.

## Outputs (where results land)

`annotate` mostly writes into the voxel table (`sdata.tables["voxels"]`):

- **Cell type predictions**: `obs["celltype_pred"]` (categorical).
- **EVoC cluster layers**: `uns["evoc_cluster_layers"]` (multiple resolutions).
- **Layer selection report**: `uns["evoc_layer_pick_report"]` (how the “best layer” was chosen).
- **Hallmark scores**: `obsm["score_gsea_hallmark"]` (ULM scores; key name is historic) and optionally `obsm["padj_gsea_hallmark"]` from ULM FDR.
- **Patch summaries**: `uns["patch_composition"]`, `uns["patch_hallmark_mean"]`, `uns["patch_grid_shape_zyx"]`.
- **Shift metrics**: `uns["patch_shift_celltype"]`, `uns["patch_shift_pathway"]`.

## Notes and pitfalls

- **Gene identifiers**: MSigDB-based scoring expects `adata.var_names` to align with the MSigDB organism’s gene symbols. Mismatched IDs can produce weak or empty enrichment.
- **Interpretation**: cell-type predictions come from gene-set enrichment of cluster pseudo-bulks. They are best used as *labels for exploration*, not ground truth.
- **Memory**: voxelization can be the dominant memory cost (dense grid). Start with coarser voxels if you are iterating.

## Best-practice tuning

- **Voxel size and memory**: `pp.voxelize` writes a dense `(genes, z, y, x)` counts tensor. Memory and compute grow roughly with \(Nz \cdot Ny \cdot Nx\). Start coarse for iteration, then tighten voxel size once `grid_shape_zyx` is acceptable.
- **Air-gapped / CI runs**: set `skip_network_msigdb=True` to avoid MSigDB-dependent steps and keep runs deterministic.

## Minimal example

```python
import chroma_tools as ch

sdata = ch.tl.annotate(
    sdata,
    organism="mouse",
    tissue_type="Brain",
    voxel_size=(2.0, 5.0, 5.0),
    skip_network_msigdb=False,
)
```

## Developer notes

Implementation-wise, `annotate` is a wrapper around:

- `chroma_tools.pp.voxelize` (optional)
- `chroma_tools.tl.foreground`
- `chroma_tools.tl.pca`
- `chroma_tools.tl.cluster_embed` (EVoC)
- MSigDB C8/M8 cell-type net + decoupler ULM over EVoC layers, followed by layer selection
- MSigDB hallmark ULM (optional)
- patch summaries (`patch_embed`) and shift metrics (`spatial_shift`)

Two implementation details matter when you are debugging:

- **Layer selection**: cell-type ULM runs per EVoC layer; the chosen layer is the one that maximizes the mean “top-vs-second” margin (see `best_evoc_layer_by_margin`).
- **Skip mode**: `skip_network_msigdb=True` still writes the same keys, but uses a dummy net and fills hallmark scores with a small zero matrix for determinism.

