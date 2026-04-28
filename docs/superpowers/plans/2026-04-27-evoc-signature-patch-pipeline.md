# EVoC, biological labeling, and 3D patch-gradient pipeline

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend chroma so that, starting from `pp.voxelize` only (no KDE), the library runs multi-resolution EVoC, matches clusters to **tissue-restricted MSigDB C8/M8** cell-type sets with **decoupler GSEA**, scores **MSigDB H/CH** hallmarks the same way, exposes a single `**tl.annotate()`** entrypoint, builds 3D patches, and computes patch-graph compositional and pathway-activity shift fields.

**Architecture:** Chroma models STARmap-style molecules on `SpatialData`. The analytical unit in this plan is a **foreground voxel** (a bin with sufficient total transcript count), not a segmented cell; the seed document’s “per-cell” steps map to **per-voxel** rows in `tables['voxels']` unless/until true cell segmentation exists. Expression features come from `images['counts']` (optionally log-transformed). EVoC exposes `cluster_layers_`; we persist all layers, summarize clusters per layer, score them with **MSigDB cell-type collections** via **decoupler GSEA**, pick one layer, assign cell-type labels, aggregate to patches, run **MSigDB hallmark** GSEA (same stack) for functional readouts, then compute neighbor divergences on composition and pathway vectors.

**Cell-type gene sets (C8/M8) — organism + tissue from the set name:** MSigDB cell-type signatures embed **organism** and **tissue context** in each gene set’s **name** (e.g. tissue or anatomical source appears in the identifier string). The implementation must (1) **parse/categorize** every C8/M8 set name into a normalized `**tissue_type`** label (and confirm consistency with the chosen `organism`), (2) expose a helper to **list** available `tissue_type` values per organism for discovery, and (3) require the **user** to pass `**organism`** and `**tissue_type**` into annotation APIs so **only gene sets matching that pair** are retained for GSEA and cell-type prediction. Hallmark sets (H/CH) are **not** filtered by tissue; only the cell-type arm uses this restriction.

**Reference data (MSigDB via decoupler):**


| Species | Cell-type gene sets                                                            | Hallmark / cancer-hallmark-style sets                                                                                                              |
| ------- | ------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| Human   | **C8** (cell type signature), subset by parsed `**tissue_type`** from set name | **H** (Hallmark)                                                                                                                                   |
| Mouse   | **M8** (cell type signature), subset by parsed `**tissue_type`** from set name | **CH** (mouse hallmark collection as exposed by the decoupler MSigDB resource—confirm exact subset name/prefix when wiring `get_resource` filters) |


Implementation loads the appropriate collection for `organism='human' | 'mouse'` (C8 vs M8), **annotates each set with parsed metadata**, **filters to the user’s `tissue_type`**, then maps `adata.var_names` to the resource’s gene identifiers. C8/M8 (filtered) stay separate from H/CH so cell-type annotation and hallmark activity remain distinct matrices. Store the chosen `organism`, `tissue_type`, and counts of retained sets in `attrs['chroma']` (or `tables['voxels'].uns`) for reproducibility.

**Tech stack:** Existing `chroma-tools` deps plus `**decoupler`** (new required dependency) for MSigDB-backed **GSEA** (`decoupler.run_gsea` or the project’s current canonical GSEA entrypoint—follow decoupler docs). KDE and any code paths that **require** `images['kde']` are removed.

**Deprecation note:** The `/write-plan` Cursor command is deprecated; this file was produced using the `writing-plans` superpower skill.

---

## Codebase map (today)


| Step                      | Module                                       | Notes                                                                     |
| ------------------------- | -------------------------------------------- | ------------------------------------------------------------------------- |
| Bin molecules             | `chroma_tools/pp/voxelize.py`                | Writes `images['counts']`, chroma `voxel_size_zyx_um`, `index_origin_zyx` |
| Smoothing                 | `chroma_tools/tl/kde.py`                     | **Remove**                                                                |
| Foreground + voxels table | `chroma_tools/tl/foreground.py`              | Currently requires `images['kde']`; **rewrite** to use `counts`           |
| PCA                       | `chroma_tools/tl/embed.py`                   | `IncrementalPCA` on `adata.X`                                             |
| kNN / UMAP                | (removed)                                    | Neighbors/UMAP are not part of the package                                |
| EVoC                      | `chroma_tools/tl/cluster.py` `cluster_embed` | Uses final `fit_predict` labels only; **extend** for `cluster_layers_`    |


Tests and callers to update: `tests/test_kde.py` (delete), `tests/test_pipeline.py`, `tests/test_benchmarks.py`, `tests/benchmarks/scaling_harness.py`, `src/chroma_tools/datasets/synthetic.py`, `notebooks/chroma_quick_start.py`, `notebooks/chroma_subset.py`, `docs/workflow.md` (only if you document the public pipeline there).

---

## New / touched files (target layout)


| File                                   | Responsibility                                                                                                                               |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/chroma_tools/tl/foreground.py`    | Build mask and voxels `AnnData` from `images['counts']`                                                                                      |
| `src/chroma_tools/tl/cluster.py`       | EVoC multi-layer fit, optional best-layer projection to labels                                                                               |
| `src/chroma_tools/tl/signature.py`     | MSigDB (C8/M8/H/CH) via decoupler; **parse set names → organism/tissue_type**; filter nets by user `tissue_type`; GSEA + layer quality       |
| `src/chroma_tools/tl/patches.py`       | 3D patch index, composition vectors, hallmark GSEA aggregates at patch level                                                                 |
| `src/chroma_tools/tl/annotate.py`      | `annotate()` orchestration: voxelize → foreground → PCA → EVoC → **tissue-filtered** C8/M8 GSEA → labels → H/CH on voxels → patches → shifts |
| `src/chroma_tools/tl/spatial_shift.py` | Patch adjacency, JS / cosine neighbor shifts                                                                                                 |
| `src/chroma_tools/_constants.py`       | New image/labels keys if needed (e.g. patch id column, cell-type label volume)                                                               |
| `tests/test_foreground_counts.py`      | Foreground without KDE                                                                                                                       |
| `tests/test_evoc_layers.py`            | Layer storage and label volume sync                                                                                                          |
| `tests/test_signatures.py`             | MSigDB net shaping mocks + GSEA/layer pick (decoupler may be mocked for speed where appropriate)                                             |
| `tests/test_patches.py`                | Patch grid and composition                                                                                                                   |
| `tests/test_spatial_shift.py`          | Divergence fields on toy graphs                                                                                                              |


Delete: `src/chroma_tools/tl/kde.py`, `tests/test_kde.py`.

**Dependency (before first decoupler import):** Add `decoupler` to `[project] dependencies` in `pyproject.toml` (pin a minimum version compatible with your Python and `anndata` stack). Re-run the non-scaling test suite after install.

---

### Task 1: Foreground from counts (replaces KDE dependency)

**Files:**

- Modify: `src/chroma_tools/tl/foreground.py`
- Modify: `src/chroma_tools/tl/__init__.py` (docstrings only if API unchanged)
- Create: `tests/test_foreground_counts.py`
- Modify: `tests/test_pipeline.py` (remove `tl.kde` step)
- **Step 1: Write the failing test**

```python
# tests/test_foreground_counts.py
from __future__ import annotations

import numpy as np

import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets import make_synthetic_starmap


def test_foreground_uses_counts_without_kde():
    df = make_synthetic_starmap(
        n_molecules=5000, n_genes=10, n_cells=3, volume=(4, 16, 16), seed=1
    )
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    s = ch.pp.voxelize(s, voxel_size=(1.0, 1.0, 1.0))
    assert Ck.E_KDE not in s.images
    s = ch.tl.foreground(s, percentile=10)
    assert Ck.T_VOXELS in s.tables
    ad = s.tables[Ck.T_VOXELS]
    assert ad.X.shape[0] > 0
    assert ad.X.shape[1] == len(ad.var_names)
    # Feature matrix should match summed counts at foreground voxels (same ordering as iz,iy,ix)
    u = s.attrs["chroma"]
    nz, ny, nx = u["grid_shape_zyx"]
    vol = s.images[Ck.E_COUNTS].data.compute()
    iz, iy, ix = ad.obs["iz"].to_numpy(), ad.obs["iy"].to_numpy(), ad.obs["ix"].to_numpy()
    row0 = vol[:, iz[0], iy[0], ix[0]].astype(np.float32)
    np.testing.assert_array_equal(np.asarray(ad.X[0, :]), row0)
```

- **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_foreground_counts.py::test_foreground_uses_counts_without_kde -v`

Expected: FAIL (e.g. `KeyError: Missing images['kde']` from current `foreground`).

- **Step 3: Implement minimal change in `foreground`**
- Replace `key_kde` default with `key_counts: str = Ck.E_COUNTS`.
- Read `s.images[key_counts].data` with shape `(n_genes, Z, Y, X)`; `total = d.sum(axis=0)` for thresholding (compute to numpy as today).
- Keep percentile logic on positive voxels unchanged.
- Build `X` from **counts** slices at `flat` indices: `raw = d2[:, flat].compute()`, cast to `float32`, optionally `np.log1p` behind a parameter `log1p_features: bool = True` (default True to mirror previous KDE scale somewhat; document that callers can set False for raw counts).
- Remove any requirement for `Ck.E_KDE`.
- **Step 4: Run tests**

Run: `python -m pytest tests/test_foreground_counts.py tests/test_voxelize.py -v`

Expected: PASS.

- **Step 5: Update end-to-end pipeline test**

In `tests/test_pipeline.py`, delete the `ch.tl.kde(...)` line; run foreground directly after voxelize.

Run: `python -m pytest tests/test_pipeline.py -v`

Expected: PASS.

- **Step 6: Commit**

```bash
git add tests/test_foreground_counts.py tests/test_pipeline.py src/chroma_tools/tl/foreground.py
git commit -m "feat(foreground): build voxels table from counts; drop KDE requirement"
```

---

### Task 2: Remove KDE module and fix downstream references

**Files:**

- Delete: `src/chroma_tools/tl/kde.py`
- Delete: `tests/test_kde.py`
- Modify: `src/chroma_tools/tl/__init__.py` (remove `kde` export)
- Modify: `tests/test_benchmarks.py`, `tests/benchmarks/scaling_harness.py`, `src/chroma_tools/datasets/synthetic.py`, notebooks under `notebooks/`
- **Step 1: Write failing import test (optional guard)**

Add a short test that `chroma_tools.tl` has no `kde` attribute:

```python
# tests/test_tl_exports.py
import chroma_tools as ch


def test_kde_removed_from_public_tl():
    assert not hasattr(ch.tl, "kde")
```

- **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_tl_exports.py -v`

Expected: FAIL while `kde` still exported.

- **Step 3: Delete module and strip references**
- Remove `kde` from `tl/__init__.py` `__all__`.
- In `scaling_harness.py`, remove `kde` step; after `voxelize`, call `foreground` (adjust timing keys).
- In `synthetic.py`, remove `kde_bandwidth` / `kde_unit` from presets or repurpose docstrings to `foreground_percentile`-only; update benchmark keys used by `test_scaling_benchmarks.py`.
- Update notebooks to the new pipeline order.
- **Step 4: Run full non-scaling suite**

Run: `python -m pytest -m "not scaling" -v`

Expected: PASS.

- **Step 5: Commit**

```bash
git add -A src/chroma_tools/tl tests notebooks src/chroma_tools/datasets/synthetic.py
git commit -m "chore: remove KDE; pipeline is voxelize then foreground"
```

---

### Task 3: Persist EVoC `cluster_layers_` on the voxels table

**Files:**

- Modify: `src/chroma_tools/tl/cluster.py`
- Create: `tests/test_evoc_layers.py`
- **Step 1: Write the failing test**

```python
# tests/test_evoc_layers.py
from __future__ import annotations

import numpy as np

import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets import make_synthetic_starmap


def test_cluster_embed_stores_evoc_cluster_layers_in_uns():
    df = make_synthetic_starmap(
        n_molecules=8000, n_genes=12, n_cells=5, volume=(5, 20, 20), seed=2
    )
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    s = ch.pp.voxelize(s, voxel_size=(1.0, 1.0, 1.0))
    s = ch.tl.foreground(s, percentile=5)
    s = ch.tl.pca(s, n_components=8, log1p=True, l2_normalize=True)
    s = ch.tl.cluster_embed(s, base_min_cluster_size=10, n_neighbors=10, random_state=0)
    ad = s.tables[Ck.T_VOXELS]
    assert "evoc_cluster_layers" in ad.uns
    layers = ad.uns["evoc_cluster_layers"]
    assert isinstance(layers, list) and len(layers) >= 1
    n = ad.n_obs
    for layer in layers:
        assert np.asarray(layer).shape == (n,)
```

- **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_evoc_layers.py -v`

Expected: FAIL (`KeyError` or missing `uns` key).

- **Step 3: Minimal implementation**

In `cluster_embed`, after constructing `clusterer = EVoC(...)`, prefer the public pattern:

```python
labels = clusterer.fit_predict(X)
layers = [np.asarray(L, dtype=np.int32) for L in clusterer.cluster_layers_]
adata.uns["evoc_cluster_layers"] = layers
adata.uns["evoc_persistence_scores"] = np.asarray(
    getattr(clusterer, "persistence_scores_", []), dtype=np.float64
)
```

Keep existing `adata.obs[key_added] = labels` aligned with `clusterer.labels_` / `fit_predict` output (they should match EVoC’s selected layer).

- **Step 4: Run tests**

Run: `python -m pytest tests/test_evoc_layers.py tests/test_pipeline.py -v`

Expected: PASS.

- **Step 5: Commit**

```bash
git add src/chroma_tools/tl/cluster.py tests/test_evoc_layers.py
git commit -m "feat(cluster): persist EVoC cluster_layers_ in AnnData.uns"
```

---

### Task 4: Per-layer cluster pseudo-bulk summaries (for annotation + QC)

**Files:**

- Create: `src/chroma_tools/tl/signature.py` (start with summarization helpers only)
- Create: `tests/test_signatures.py`
- **Step 1: Write the failing test**

```python
# tests/test_signatures.py
from __future__ import annotations

import numpy as np
import pandas as pd

from chroma_tools.tl.signature import cluster_mean_expression


def test_cluster_mean_expression_shape_and_ordering():
    rng = np.random.default_rng(0)
    n_obs, n_genes = 100, 20
    X = rng.normal(size=(n_obs, n_genes)).astype(np.float32)
    labels = rng.integers(0, 4, size=n_obs)
    var_names = [f"g{i}" for i in range(n_genes)]
    mean_df = cluster_mean_expression(X, labels, var_names)
    assert mean_df.shape == (4, n_genes)
    assert list(mean_df.columns) == var_names
    m0 = X[labels == 0].mean(axis=0)
    np.testing.assert_allclose(mean_df.loc[0].to_numpy(), m0, rtol=1e-5)
```

- **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_signatures.py::test_cluster_mean_expression_shape_and_ordering -v`

Expected: FAIL (import error).

- **Step 3: Implement `cluster_mean_expression`**
- Input: `X` as dense or CSR from `adata.X`, integer `labels` (include `-1` as noise bucket if present).
- Output: `pandas.DataFrame` index = sorted unique cluster id, columns = gene names, values = column means.
- Skip label `-1` or map to NaN row depending on a flag `drop_noise: bool = True`; document behavior.
- **Step 4: Run test**

Expected: PASS.

- **Step 5: Commit**

```bash
git add src/chroma_tools/tl/signature.py tests/test_signatures.py
git commit -m "feat(signature): cluster pseudo-bulk mean expression helper"
```

---

### Task 5: MSigDB C8/M8 — name parsing, tissue filter, decoupler GSEA, EVoC layer pick

**Files:**

- Modify: `src/chroma_tools/tl/signature.py`
- Modify: `tests/test_signatures.py`

**Data contract:**

- `organism='human'` → load MSigDB **C8** only; `organism='mouse'` → **M8** only.
- `**parse_celltype_set_name(set_name: str, organism: Literal['human','mouse']) -> ParsedCelltypeSet`**: returns at least `**tissue_type**` (normalized string, e.g. `"LUAD"` / `"lung"` per your naming table) and optionally raw tokens for debugging. Rules must be **documented in the module** (table or regex list) and covered by **hermetic** unit tests on **representative MSigDB strings** (no network). If a set name cannot be parsed, either drop it with a logged warning or map to `"unknown"` and **exclude** from filtered nets unless the user explicitly opts in—pick one policy and test it.
- `**load_msigdb_celltype_net(organism, tissue_type: str)`**: load full C8/M8 resource via decoupler, attach parsed `tissue_type` per `source` (gene set id), **filter rows** to `organism` consistency + `**tissue_type` match** (exact string after normalization; support optional `tissue_type_aliases: dict[str, str] | None` later if needed). Raise `**ValueError`** if zero sets remain (clear message: suggest `list_celltype_tissue_types(organism)`).
- `**list_celltype_tissue_types(organism) -> list[str]**`: sorted unique `tissue_type` values from the loaded collection (cached per process/session if useful). Used by notebooks/CLI and error messages.
- Return value: decoupler-style **network** `DataFrame` (`source` = set name, `target` = gene symbol, …).
- H/CH are **not** used in this task (reserved for Task 8 hallmarks).
- **Step 1: Write the failing test (layer margin stays deterministic)**

Keep a **fast** unit test that does not download MSigDB: feed synthetic GSEA-like score matrices (clusters × gene sets) into `best_evoc_layer_by_margin` and assert the same behavior as before.

```python
def test_best_layer_by_dominant_signature_margin():
    import pandas as pd
    from chroma_tools.tl.signature import best_evoc_layer_by_margin

    # Synthetic GSEA scores: rows = clusters, cols = MSigDB set names
    s0 = pd.DataFrame([[5.0, 1.0], [0.5, 4.0]], index=[0, 1], columns=["SET_A", "SET_B"])
    s1 = pd.DataFrame(
        [[5.0, 0.2, 0.1], [0.1, 4.0, 0.2], [0.2, 0.1, 3.0]],
        index=[0, 1, 2],
        columns=["SET_A", "SET_B", "SET_C"],
    )
    idx, report = best_evoc_layer_by_margin([s0, s1])
    assert idx == 0
    assert report["layer_scores"][0] >= report["layer_scores"][1]
```

Add **hermetic** tests for **name parsing + filtering**:

```python
def test_filter_celltype_net_by_tissue():
    import pandas as pd
    from chroma_tools.tl.signature import filter_celltype_net_by_tissue

    # Toy net mimicking decoupler long format; source strings must match parse_celltype_set_name rules
    net = pd.DataFrame({
        "source": ["C8_LUNG_TYPE_A__GENESET1", "C8_LIVER_TYPE_B__GENESET2"],
        "target": ["TP53", "ALB"],
    })
    # After you define parsing rules, assert parse_celltype_set_name maps first row to tissue "lung" etc.
    sub = filter_celltype_net_by_tissue(net, organism="human", tissue_type="lung")
    assert sub["source"].nunique() == 1
```

(Adjust toy `source` strings to match the real parsing rules you document.)

Add a test **marked** `@pytest.mark.network` that calls `load_msigdb_celltype_net("human", tissue_type=<one known from live data>)`, asserts non-empty net, all sets C8, and intersection with a tiny `AnnData`—skip if offline.

- **Step 2: Implement `gsea_cluster_pseudobulk`**

For each EVoC layer:

1. Build cluster pseudo-bulk with `cluster_mean_expression` (Task 4) on `adata.X` (voxels × genes).
2. For each cluster, form a **ranked gene list** (decoupler convention: e.g. sort by expression or signal-to-noise vs global mean—document the exact ranking statistic).
3. Run `**decoupler.run_gsea`** with the **tissue-filtered** C8 or M8 net and the pseudo-bulk matrix transposed to samples = clusters.

Pass `**organism`** and `**tissue_type**` through to this step; persist them in the report dict / `uns`.

Output: per layer, a `DataFrame` clusters × gene-set names (only filtered sets) with GSEA scores (NES or the column decoupler returns—pick one and stick to it in `uns` metadata).

- **Step 3: `best_evoc_layer_by_margin`**

On each layer’s GSEA matrix, per cluster compute `top - second` gene-set score; aggregate to one layer score (mean positive margin or fraction above `tau`, default `0.25`). Return winning layer index + report dict for `annotate()` / QC.

- **Step 4: RED / GREEN / Commit**

Suggested commit message: `feat(signature): MSigDB C8/M8 tissue-filtered GSEA for EVoC layer selection`

---

### Task 6: Assign cell-type labels (tissue-filtered MSigDB C8/M8 names) for the chosen layer

**Files:**

- Modify: `src/chroma_tools/tl/signature.py`
- Modify: `src/chroma_tools/tl/cluster.py` (thin wrapper that writes `obs` + optional `labels` volume)
- Create tests in `tests/test_signatures.py` or `tests/test_celltype_labels.py`
- **Step 1: Failing test**

Build a tiny synthetic `AnnData` with 6 obs, fixed `uns['evoc_cluster_layers']`, and a **precomputed GSEA matrix** (clusters × MSigDB set names) that already reflects a **single tissue** panel; call `assign_celltypes_from_gsea_layer(ad, layer_index=0, gsea_by_layer=..., min_nes=..., tissue_type="lung")` (signature should accept the same `**tissue_type`** / `**organism**` as Task 5 for sanity checks) and assert `ad.obs['celltype_pred']` uses **set names** from the filtered columns only.

- **Step 2: Implement**
- Map each cluster id to **argmax GSEA score** among **tissue-filtered cell-type** columns only (same net as Task 5 for the user’s `organism` + `tissue_type`).
- If max score < `min_nes` (or below a chosen decoupler threshold) use `"ambiguous"`.
- Broadcast cluster → voxel via the chosen layer’s labels; write `obs['celltype_pred']`.
- Persist `annotation_organism`, `annotation_tissue_type`, and `n_msigdb_celltype_sets_used` on `adata.uns` or `s.attrs['chroma']`.
- Optional: `labels['celltype']` as category codes + 1 (0 = background) using `iz, iy, ix`.
- **Step 3: Integration test** with `make_synthetic_starmap` through `cluster_embed` + assignment (may use mocked GSEA for speed).

Commit: `feat: propagate tissue-filtered MSigDB cell-type labels to voxels and 3D label volume`

---

### Task 7: 3D patches over the voxel grid

**Files:**

- Create: `src/chroma_tools/tl/patches.py`
- Create: `tests/test_patches.py`
- Modify: `src/chroma_tools/tl/__init__.py` exports
- **Step 1: Failing test**

```python
def test_patch_cover_grid_counts():
    from chroma_tools.tl.patches import voxel_to_patch_indices

    # grid 10x10x10, patch 4^3, stride 2 -> expect coverage along axis 0: starts 0,2,4,6 -> 4 patches; last patch clipped or dropped — define policy in docstring
    out = voxel_to_patch_indices(grid_shape_zyx=(10, 10, 10), patch_size_zyx=(4, 4, 4), stride_zyx=(2, 2, 2))
    assert out.patch_grid_shape_zyx[0] == 4
    assert out.voxel_patch_index.shape == (10, 10, 10)
    assert out.voxel_patch_index.min() >= 0
```

Choose and document a single policy: **clipped windows** (last patch may be smaller) or **valid patches only** (drop incomplete); test must encode the chosen policy.

- **Step 2: Implement** a small dataclass `PatchGrid` with:
- `patch_id` raveled index,
- `voxel_to_patches` as list of lists or CSR (voxel may belong to multiple patches if stride < patch size),
- helper `patch_centers_zyx` in voxel indices for plotting.
- **Step 3: Composition vector**

```python
def patch_composition(label_volume_zyx, voxel_celltype_codes_zyx, patch_grid) -> np.ndarray:
    """Return shape (n_patches, n_labels) proportions that sum to 1 per patch."""
```

Failing test: known 2x2x2 toy volumes with deterministic proportions.

Commit: `feat(patches): 3D sliding windows and composition histograms`

---

### Task 8: MSigDB H / CH hallmark activity via decoupler GSEA (voxel and patch)

**Files:**

- Modify: `src/chroma_tools/tl/signature.py` (hallmark net loader) and/or `src/chroma_tools/tl/patches.py` (aggregation)
- Modify: `tests/test_patches.py`

**Data contract:**

- `organism='human'` → MSigDB **H** (Hallmark) gene sets.
- `organism='mouse'` → MSigDB **CH** (mouse hallmark collection—match decoupler resource filters to the CH collection the project standardizes on).
- **Step 1: Failing test (hermetic)**

With a 6-gene toy `AnnData` (n_obs=4) and a **2-row** decoupler net `DataFrame` mimicking hallmark sets, mock `decoupler.run_gsea` to return a fixed `obsm['gsea_hallmark']` shape `(n_obs, n_sets)`; call `add_hallmark_gsea(adata, organism='human', net_override=...)` and assert shape/column names. This keeps CI off the network.

- **Step 2: Implement `load_msigdb_hallmark_net(organism)`**

Mirror Task 5 loader but filter **H** vs **CH** only; no mixing with C8/M8.

- **Step 3: Voxel-level GSEA**

Run `**decoupler.run_gsea`** with samples = voxels (rows of `adata`). Document runtime: for large `n_obs`, support **batching** or pre-chunked Dask-backed workflows; minimum viable version may subsample voxels behind a flag—if so, document in `annotate()` kwargs.

Store results in `adata.obsm['gsea_hallmark']` (or `uns` + dense matrix) with stable column order.

- **Step 4: Patch aggregation**

For each patch, **mean** (or median) hallmark GSEA scores across member voxels; build `AnnData` `tables['patches']` or store matrix in `SpatialData` attrs—match whatever Task 10’s `annotate()` promises.

- **Step 5: Network integration test (optional)**

`@pytest.mark.network` full decoupler + MSigDB smoke test for one organism.

Commit: `feat: MSigDB H/CH hallmark GSEA on voxels and patch means`

---

### Task 9: Patch adjacency and shift fields

**Files:**

- Create: `src/chroma_tools/tl/spatial_shift.py`
- Create: `tests/test_spatial_shift.py`
- **Step 1: Failing test for adjacency**

```python
def test_six_neighbor_adjacency_3d_grid():
    from chroma_tools.tl.spatial_shift import patch_adjacency_six

    adj = patch_adjacency_six(patch_grid_shape_zyx=(3, 4, 5))
    pid = 1 * (4 * 5) + 2 * 5 + 3  # example: encode z,y,x row-major
    nbrs = adj[pid]
    assert len(nbrs) <= 6
```

- **Step 2: Implement `jensen_shannon_divergence(p, q)`** and `patch_shift_composition(composition, adj, agg=np.mean)` returning vector length `n_patches`.
- **Step 3: Pathway shift (hallmark GSEA)**

On **z-scored** patch hallmark matrix from Task 8 (`obsm['gsea_hallmark']` aggregated to patches, shape `n_patches × n_hallmarks`), distance between patch and neighbor: Euclidean or cosine; aggregate with `mean`.

Failing test: two-patch toy with known divergence.

Commit: `feat: patch lattice adjacency and compositional/pathway shift fields`

---

### Task 10: `annotate()` orchestration API

**Files:**

- Create: `src/chroma_tools/tl/annotate.py` exporting `**annotate(sdata, *, organism, ...)`**
- Modify: `src/chroma_tools/tl/__init__.py` — `from chroma_tools.tl.annotate import annotate` and add to `__all__`

**Behavior (high level):**

1. Require or run `**pp.voxelize`** (caller may pass already-voxelized `SpatialData`).
2. `tl.foreground` → `tl.pca` → `tl.cluster_embed` (layers in `uns`).
3. `**organism` + `tissue_type` (required)** → load C8/M8, **parse names**, **restrict gene sets** → GSEA on cluster pseudo-bulk → **layer pick** → **cell-type labels** on voxels (Task 5–6).
4. **MSigDB H/CH** GSEA on voxels (still keyed by `**organism`** only; no tissue filter) → aggregate to **patches** (Task 8).
5. Patch **composition** + **spatial shift** fields (Tasks 7, 9).

**Signature sketch:**

```python
def annotate(
    sdata: SpatialData,
    *,
    organism: Literal["human", "mouse"],
    tissue_type: str,
    voxel_size: tuple[float, float, float] = (2.0, 5.0, 5.0),
    run_voxelize: bool = True,
    foreground_percentile: float = 25.0,
    pca_n_components: int = 30,
    patch_size_zyx: tuple[int, int, int] = (4, 4, 4),
    stride_zyx: tuple[int, int, int] = (2, 2, 2),
    random_state: int | None = 0,
    copy: bool = False,
) -> SpatialData:
    ...
```

- `**tissue_type**`: must match a **normalized** label produced by `parse_celltype_set_name` for the chosen collection (callers can discover values via `list_celltype_tissue_types` before `annotate`).
- Document which results land in `tables['voxels'].obs`, `obsm`, `tables['patches']`, `labels`, and `attrs['chroma']`, including `**annotation_tissue_type`** / `**annotation_organism**` / set counts.
- **Step 1: Failing integration test** in `tests/test_pipeline.py` (or `tests/test_annotate.py`) calling `ch.tl.annotate(..., organism=..., tissue_type=...)` on `make_synthetic_starmap` with **mocked** decoupler where needed so CI stays fast; assert `celltype_pred` and hallmark `obsm` keys exist.

Keep orchestration **optional** for power users; core logic remains unit-tested without full `SpatialData` where possible.

---

## Verification checklist (TDD)

Before claiming the milestone done:

- Every new function has a test that **failed** before implementation (RED) and passes after (GREEN).
- `python -m pytest -m "not scaling" -v` is pristine.
- Network-marked tests (`MSigDB` fetch) are skipped by default in CI if appropriate.
- Notebooks run: `marimo edit notebooks/chroma_quick_start.py` or export executes through voxelize without KDE; update quick start to mention `tl.annotate` where useful.
- `ruff check src tests` clean for touched files.

---

## Self-review

**1. Spec coverage**


| Seed phase                             | Tasks                                                                                                                                   |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| 1 EVoC + embeddings                    | Tasks 1–3 (counts features, PCA unchanged), Task 4 summaries                                                                            |
| 2 Reference + scoring + layer + labels | Tasks 5–6 (C8/M8 name → **tissue_type**, user `**organism` + `tissue_type`** filter, decoupler GSEA)                                    |
| 3 Voxels + patches + pathway           | Tasks 1 (voxel features), 7–8 (MSigDB H/CH + GSEA)                                                                                      |
| Orchestration                          | Task 10 (`annotate()`)                                                                                                                  |
| 4 Spatial shifts                       | Task 9                                                                                                                                  |
| 5 Validation / rare cells              | Add notebook / exploratory tests later; optional `tests/test_rare_type_patch.py` for composition sensitivity (not blocking first merge) |


**2. Placeholder scan:** No TBD sections; numeric policies (patch clipping, `tau`, `min_score`) must be fixed in code and tests when implementing.

**3. Type consistency:** `evoc_cluster_layers` is `list[np.ndarray]` of shape `(n_obs,)`. Cell-type labels come from **tissue-filtered** MSigDB C8/M8 **set names**; `tissue_type` in API is the **user-chosen** normalized label matching `**parse_celltype_set_name`**. Hallmark columns come from H/CH (no tissue filter). Patch functions use `tuple[int,int,int]` for ZYX shapes to match chroma’s existing convention. `organism` is only `"human"` | `"mouse"` for MSigDB resource selection.

---

## Execution handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-27-evoc-signature-patch-pipeline.md`.

**1. Subagent-driven (recommended)** — dispatch a fresh subagent per task, review between tasks.

**2. Inline execution** — run tasks in this session using `executing-plans`, batched with checkpoints.

Which approach do you want?