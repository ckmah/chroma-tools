# Hallmark scoring: MSigDB H

Hallmark scoring adds a compact set of pathway-level features to each voxel, based on MSigDB hallmark gene sets and decoupler ULM (univariate linear model).

## What it does (conceptual)

Given the voxel-by-gene matrix, hallmark scoring computes, for each voxel, enrichment scores over hallmark gene sets. These scores can be used as:

- per-voxel pathway features
- inputs to patch-level summaries (mean hallmark profile per patch)
- a substrate for spatial “pathway shift” metrics

## When to use it

Use hallmark scoring when you want pathway-level variation across space, not just discrete cell-type labels.

## Outputs (where results land)

On the voxel AnnData (`sdata.tables["voxels"]`):

- `obsm["score_gsea_hallmark"]`: hallmark score matrix
- `obsm["padj_gsea_hallmark"]` (optional): adjusted p-values if provided by the backend

## Notes and pitfalls

- **Interpretation**: hallmark scores are enrichment statistics, not direct expression. Compare patterns, gradients, and contrasts rather than absolute magnitudes across unrelated datasets.
- **Skip mode**: in `annotate(skip_network_msigdb=True)`, hallmark scores are filled with a small deterministic zero matrix so downstream code can assume the key exists.

## Best-practice tuning

- **Network access**: hallmark scoring may require network access and can take time on first run. Use `skip_network_msigdb=True` for offline or test environments.

## Developer notes

Implementation uses a vendored hallmark GMT parsed into a `source`/`target` net and passed through `decoupler.mt.ulm`. Results are stored as `score_gsea_hallmark` (historical key name; scores come from ULM, not GSEA).

