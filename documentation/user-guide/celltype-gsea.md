# Cell-type scoring: MSigDB C8/M8 + decoupler ULM

This stage assigns a **predicted cell-type gene-set label** to each voxel by combining EVoC cluster layers with decoupler ULM (univariate linear model) enrichment over MSigDB gene sets.

## What it does (conceptual)

1. EVoC produces multiple cluster labelings (“layers”).
2. For each layer, voxels in the same cluster are aggregated into a **cluster pseudo-bulk** profile (mean expression per gene).
3. decoupler’s ULM is run on the pseudo-bulk profiles using an MSigDB cell-type collection:
   - **C8** for human (`organism="human"`)
   - **M8** for mouse (`organism="mouse"`)
4. One EVoC layer is selected as “best” using an enrichment-margin heuristic.
5. Each voxel inherits the top-scoring gene set of its cluster as `celltype_pred`.

The output is designed for exploration: it is a compact, gene-set driven label that helps you interpret clusters in spatial context.

## Tissue filtering (why `tissue_type` exists)

MSigDB C8/M8 contains many tissue-specific cell-type sets. `tissue_type` filters the gene-set network to those whose names match the selected tissue. This reduces spurious matches and speeds up scoring by shrinking the set universe.

## Outputs (where results land)

On the voxel AnnData (`sdata.tables["voxels"]`):

- `obs["celltype_pred"]`: categorical predicted label per voxel
- `uns["evoc_layer_pick_report"]`: report containing the per-layer selection scores

## Notes and pitfalls

- **Gene ID compatibility**: enrichment depends on overlap between `var_names` and the gene sets. If you use non-symbol IDs, map them first.
- **Low-signal clusters**: when all scores are low, the assigned label may be ambiguous. Treat this as a cue to adjust preprocessing, voxel size, foregrounding, or representation.
- **Tissue mismatch**: a wrong `tissue_type` can eliminate the relevant gene sets or bias the result.

## Best-practice tuning

- **Gene identifiers**: real annotation expects `tables["voxels"].var_names` to be gene symbols for the chosen organism. If you have Ensembl IDs or custom names, map to symbols first (or use `skip_network_msigdb=True` while developing).
- **Network access**: MSigDB-based scoring may require network access and can take time on first run. Use `skip_network_msigdb=True` for offline or test environments.

## Developer notes

The implementation lives in `chroma_tools.tl.signature` and is used from `score_celltypes` / `annotate`.

Key mechanics:

- **MSigDB as a “net”**: gene sets are parsed into a long `DataFrame` with columns `source` (set name) and `target` (gene).
- **Pseudo-bulk**: cluster mean expression is computed (dense conversion if needed), then wrapped into a small AnnData and passed to `decoupler.mt.ulm`.
- **Layer selection**: `best_evoc_layer_by_margin` scores each layer by the mean margin between the top and second gene-set score per cluster (with a small threshold `tau` for robustness). The layer with the highest score is selected.
- **Voxel assignment**: the selected layer’s cluster id is mapped to the cluster’s top gene-set label. Noise clusters (negative labels) are assigned `"noise"`.

