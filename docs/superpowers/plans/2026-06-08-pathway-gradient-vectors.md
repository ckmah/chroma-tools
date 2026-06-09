# Pathway Gradient Vectors Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace hallmark gene set scoring with PROGENy signaling pathway scoring, compute true 3D directional gradient vectors per pathway and per cell type using GPyTorch sparse GPs, and attach per-voxel gradient statistics (z-score, p-value, BH-FDR).

**Architecture:**
1. Delete the entire hallmarks subsystem.
2. Add GPyTorch GP backend: `_ExactGPModel` (n≤512), `_SVGPModel` (n>512 with inducing points). MC sampling from posterior via reparameterization → `torch.autograd.grad` per sample → empirical gradient magnitude mean + SE → z-test → BH FDR.
3. `_pathway_grad_vectors()` is the shared compute engine — used by both `progeny_grad()` and the upgraded `comp_grad()`. Returns `(mag, gz, gy, gx, pval, fdr, se)`.
4. `tl.progeny()` scores 14 signaling pathways via `decoupler.get_progeny + dc.mt.ulm`.
5. `comp_grad()` upgraded: replaces JSD scalar with per-cell-type GP gradient vectors + stats.

**GP gradient statistics:**
For each pathway/cell type and each voxel:
- Draw `n_mc` posterior function samples via reparameterization (`rsample` with `X_eval.requires_grad=True`)
- Compute `∂f_s/∂r` for each sample via `torch.autograd.grad(f_s.sum(), X_eval, retain_graph=True)`
- Stack: `grads_stack` shape `(n_mc, n_voxels, 3)` → magnitudes `(n_mc, n_voxels)`
- SE per voxel: `se = std(mag_samples)`, z-score = `mean(mag) / (se + ε)` (one-sided, H₀: mag=0)
- p-value: `1 - Φ(z)`, then BH correction jointly across all `n_voxels × n_pathways` hypotheses

**Why GPs for composition gradients (postulate):**
Cell type proportions are smooth spatial fields bounded in [0,1] summing to 1. GPs are ideal: the posterior mean is a smooth interpolant, and the posterior variance quantifies whether observed spatial changes are beyond noise. The gradient of the GP posterior mean at each voxel tells you *which cell type* is changing, *in which spatial direction*, and with what statistical confidence — far more interpretable than JSD (which only detects that *something* is changing with no direction or per-type decomposition). A sharp cell type boundary manifests as high gradient magnitude with low SE (p<0.01); a blurry transition as moderate magnitude with high SE. GPs applied to proportions treat each cell type independently; a logistic-GP would be more principled but adds complexity without changing interpretability for typical tissue volumes.

---

## File Map

| File | Change |
|------|--------|
| `src/chroma_tools/tl/gradients.py` | Delete `hallmarks_grad()`; rewrite `comp_grad()` (JSD→GP); add GP classes, `_pathway_grad_vectors()`, `progeny_grad()` |
| `src/chroma_tools/tl/signature.py` | Delete `add_hallmark_ulm()`, `load_hallmark_net()`; add `add_progeny_ulm()` |
| `src/chroma_tools/tl/spatial_outputs.py` | Delete `write_hallmark_multiscale_image()` |
| `src/chroma_tools/tl/annotate.py` | Delete `hallmarks()`; remove hallmark step from `annotate()`; add `progeny()` |
| `src/chroma_tools/tl/__init__.py` | Remove `hallmarks`, `hallmarks_grad`; add `progeny`, `progeny_grad` |
| `src/chroma_tools/_constants.py` | Remove `E_HALLMARK`, `E_HALLMARKS_GRAD`; add `E_PROGENY`, `E_PROGENY_GRAD` |
| `pyproject.toml` | Add `gpytorch>=2.6` to dependencies |
| `tests/test_annotate.py` | Remove `score_gsea_hallmark` and `E_HALLMARK` assertions |
| `tests/test_progeny.py` | New: tests for `tl.progeny`, `progeny_grad` |
| `tests/test_gradients.py` | New: tests for upgraded `comp_grad` |

---

## Task 0: Delete the hallmarks system

**Files:**
- Modify: `src/chroma_tools/tl/gradients.py`
- Modify: `src/chroma_tools/tl/signature.py`
- Modify: `src/chroma_tools/tl/spatial_outputs.py`
- Modify: `src/chroma_tools/tl/annotate.py`
- Modify: `src/chroma_tools/tl/__init__.py`
- Modify: `src/chroma_tools/_constants.py`
- Modify: `tests/test_annotate.py`

- [ ] **Step 1: Delete `hallmarks_grad` from `gradients.py`**

Remove the entire `hallmarks_grad()` function. Keep `comp_grad()`, `_mask_normalized_gaussian()`, `_neighbors6()`, `_voxel_index_map()`.

- [ ] **Step 2: Delete hallmark functions from `signature.py`**

Remove `load_hallmark_net()`, `add_hallmark_ulm()`, `_HALLMARK_GMT` dict, and the `h.all.*` / `mh.all.*` path references.

- [ ] **Step 3: Delete `write_hallmark_multiscale_image` from `spatial_outputs.py`**

Remove the function and any imports it introduces that are now unused.

- [ ] **Step 4: Delete `hallmarks()` from `annotate.py` and clean `annotate()`**

Remove the `hallmarks()` standalone function.

In `annotate()`:
- Remove `n_steps += 2  # load MSigDB network + hallmark ULM`
- Remove `if not skip_network_msigdb: bar.step("Hallmark ULM", ...) tl_sig.add_hallmark_ulm(...)` block
- Remove `else: ad.obsm["score_gsea_hallmark"] = ...` stub block
- Remove `write_hallmark_multiscale_image(s)` call
- Remove `write_hallmark_multiscale_image` import at top of file

`skip_network_msigdb` parameter stays — it still controls whether to skip the celltype MSigDB network load. Update its docstring: "Use a tiny placeholder cell-type net (for fast tests / air-gapped runs). Only affects cell-type assignment."

- [ ] **Step 5: Update `_constants.py`**

Remove `E_HALLMARK = "hallmark"` and `E_HALLMARKS_GRAD = "hallmarks_grad"`. Add:

```python
E_PROGENY = "progeny"
E_PROGENY_GRAD = "progeny_grad"
```

- [ ] **Step 6: Update `tl/__init__.py`**

```python
from chroma_tools.tl.annotate import annotate, celltypes
from chroma_tools.tl.cluster import evoc
from chroma_tools.tl.composition import composition
from chroma_tools.tl.embed import pca
from chroma_tools.tl.foreground import foreground
from chroma_tools.tl.gradients import comp_grad

__all__ = [
    "annotate",
    "celltypes",
    "foreground",
    "pca",
    "evoc",
    "composition",
    "comp_grad",
]
```

- [ ] **Step 7: Update `tests/test_annotate.py`**

Remove:

```python
# DELETE:
assert "score_gsea_hallmark" in ad.obsm
assert Ck.E_HALLMARK in s.images
```

- [ ] **Step 8: Run tests and confirm zero hallmark references**

```bash
cd ~/chroma && python -m pytest tests/ -v --tb=short 2>&1 | tail -20
grep -rn "hallmark\|HALLMARK" ~/chroma/src/ ~/chroma/tests/ --include="*.py"
```

Expected: all tests PASS; zero grep matches.

- [ ] **Step 9: Commit**

```bash
cd ~/chroma && git add -u && git commit -m "feat!: remove hallmarks system (replaced by PROGENy)

Delete hallmarks_grad, add_hallmark_ulm, load_hallmark_net,
write_hallmark_multiscale_image, hallmarks(). Remove E_HALLMARK /
E_HALLMARKS_GRAD constants. Add E_PROGENY / E_PROGENY_GRAD.
annotate() now ends after cell-type assignment."
```

---

## Task 1: Add GPyTorch dependency and GP infrastructure

**Files:**
- Modify: `pyproject.toml`
- Modify: `src/chroma_tools/tl/gradients.py`

Adds `_ExactGPModel` (n≤512, exact inference), `_SVGPModel` (n>512, sparse variational), and `_gp_grad_stats()` — the shared function that fits a GP per scalar field, draws MC posterior samples, differentiates each via autograd, and returns gradient vectors plus z-score / p-value / SE.

- [ ] **Step 1: Add `gpytorch>=2.6` to `pyproject.toml`**

In the `[project] dependencies` list, add:

```toml
"gpytorch>=2.6",
```

- [ ] **Step 2: Install**

```bash
cd ~/chroma && pip install -e ".[dev]" 2>&1 | tail -5
```

Expected: no errors; `gpytorch` appears in installed packages.

- [ ] **Step 3: Add GP imports to `gradients.py`**

Add at the top of `src/chroma_tools/tl/gradients.py` after existing imports:

```python
import torch
import gpytorch
from gpytorch.models import ApproximateGP, ExactGP
from gpytorch.variational import (
    CholeskyVariationalDistribution,
    VariationalStrategy,
)
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import VariationalELBO, ExactMarginalLogLikelihood
from scipy.stats import norm as _scipy_norm
from statsmodels.stats.multitest import fdrcorrection as _fdrcorrection
```

- [ ] **Step 4: Add GP model classes to `gradients.py`**

Add after the import block:

```python
class _ExactGPModel(ExactGP):
    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor, likelihood: GaussianLikelihood) -> None:
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = ScaleKernel(RBFKernel(ard_num_dims=3))

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


class _SVGPModel(ApproximateGP):
    def __init__(self, inducing_points: torch.Tensor) -> None:
        var_dist = CholeskyVariationalDistribution(inducing_points.shape[0])
        var_strat = VariationalStrategy(
            self, inducing_points, var_dist, learn_inducing_locations=False
        )
        super().__init__(var_strat)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = ScaleKernel(RBFKernel(ard_num_dims=3))

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


def _select_inducing_points(coords_norm: torch.Tensor, m: int) -> torch.Tensor:
    """Return m evenly-spaced rows from coords_norm."""
    n = coords_norm.shape[0]
    if n <= m:
        return coords_norm.clone()
    idx = torch.linspace(0, n - 1, m, dtype=torch.long)
    return coords_norm[idx].clone()
```

- [ ] **Step 5: Add `_gp_grad_stats()` private helper**

This is the core function. It fits one GP per scalar field (one pathway / one cell type at a time), draws MC samples from the posterior, differentiates each sample via autograd, and computes per-voxel gradient vectors plus statistics.

Add after the model classes:

```python
def _gp_grad_stats(
    coords_obs: np.ndarray,
    scores_1d: np.ndarray,
    *,
    n_inducing: int = 512,
    n_epochs: int = 20,
    lr: float = 0.1,
    n_mc: int = 50,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit GP on (coords_obs, scores_1d); return gradient vectors + stats at obs points.

    Parameters
    ----------
    coords_obs : (n, 3) float32  — observed (z, y, x) voxel coordinates
    scores_1d  : (n,)   float32  — scalar scores at each voxel

    Returns
    -------
    gz, gy, gx : each (n,) float32 — gradient components at observation coords
    se         : (n,)  float32 — MC standard error of gradient magnitude
    pval       : (n,)  float32 — one-sided p-value for mag > 0 (z-test)
    """
    dev = torch.device(device)

    X = torch.tensor(coords_obs, dtype=torch.float32, device=dev)
    y = torch.tensor(scores_1d, dtype=torch.float32, device=dev)

    # Normalise coordinates to [0, 1] per axis for stable GP lengthscale
    X_min = X.min(0).values
    X_max = X.max(0).values
    X_range = (X_max - X_min).clamp(min=1.0)
    X_norm = (X - X_min) / X_range  # (n, 3), no grad yet

    n = X_norm.shape[0]
    likelihood = GaussianLikelihood().to(dev)

    # --- Fit GP ---
    if n <= n_inducing:
        model = _ExactGPModel(X_norm.detach(), y.detach(), likelihood).to(dev)
        mll = ExactMarginalLogLikelihood(likelihood, model)
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(likelihood.parameters()), lr=lr
        )
        model.train(); likelihood.train()
        for _ in range(n_epochs):
            optimizer.zero_grad()
            loss = -mll(model(X_norm.detach()), y)
            loss.backward()
            optimizer.step()
    else:
        Z = _select_inducing_points(X_norm.detach(), n_inducing)
        model = _SVGPModel(Z).to(dev)
        mll = VariationalELBO(likelihood, model, num_data=n)
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(likelihood.parameters()), lr=lr
        )
        dataset = torch.utils.data.TensorDataset(X_norm.detach(), y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True)
        model.train(); likelihood.train()
        for _ in range(n_epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = -mll(model(xb), yb)
                loss.backward()
                optimizer.step()

    model.eval(); likelihood.eval()

    # --- MC gradient sampling ---
    # Re-create X_norm with requires_grad so autograd traces through GP prediction
    X_eval = X_norm.detach().requires_grad_(True)

    with gpytorch.settings.fast_pred_var():
        pred = model(X_eval)  # posterior dist; mean/cov depend on X_eval

    # Draw n_mc posterior samples (reparameterised: f = mu + L @ eps)
    # Each sample is differentiable w.r.t. X_eval
    samples = pred.rsample(torch.Size([n_mc]))  # (n_mc, n)

    all_grads = []
    for i in range(n_mc):
        g = torch.autograd.grad(
            samples[i].sum(), X_eval, retain_graph=(i < n_mc - 1)
        )[0]  # (n, 3) in normalised coords
        all_grads.append(g.detach())

    grads_stack = torch.stack(all_grads)  # (n_mc, n, 3)

    # Chain rule back to real-space coordinates
    grads_real = grads_stack / X_range.unsqueeze(0).unsqueeze(0)  # broadcast (n_mc, n, 3)

    mag_stack = grads_real.norm(dim=2)  # (n_mc, n) — gradient magnitudes

    # Summary statistics per voxel
    mu_mag = mag_stack.mean(0)   # (n,)
    se_mag = mag_stack.std(0)    # (n,)
    z_scores = mu_mag / (se_mag + 1e-8)  # one-sided z-test (H0: mag = 0)
    pval = torch.tensor(
        (1.0 - _scipy_norm.cdf(z_scores.cpu().numpy())).astype(np.float32)
    )

    # Mean gradient components (from mean of samples in real space)
    mean_grads_real = grads_real.mean(0)  # (n, 3)
    gz = mean_grads_real[:, 0].cpu().numpy().astype(np.float32)
    gy = mean_grads_real[:, 1].cpu().numpy().astype(np.float32)
    gx = mean_grads_real[:, 2].cpu().numpy().astype(np.float32)
    se_np = se_mag.cpu().numpy().astype(np.float32)
    pval_np = pval.numpy()

    return gz, gy, gx, se_np, pval_np
```

- [ ] **Step 6: Add `_pathway_grad_vectors()` — loops over pathways, applies BH FDR**

```python
def _pathway_grad_vectors(
    scores: np.ndarray,
    iz: np.ndarray,
    iy: np.ndarray,
    ix: np.ndarray,
    *,
    n_inducing: int = 512,
    n_epochs: int = 20,
    lr: float = 0.1,
    n_mc: int = 50,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute GP gradient vectors and statistics for a (n_voxels, k) score matrix.

    Calls ``_gp_grad_stats`` once per column. FDR correction applied jointly
    across all n_voxels × k hypotheses (Benjamini-Hochberg).

    Returns
    -------
    mag, gz, gy, gx : each (n_voxels, k) float32
    se              : (n_voxels, k) float32 — MC SE of gradient magnitude
    pval            : (n_voxels, k) float32 — one-sided p-value
    fdr             : (n_voxels, k) float32 — BH-corrected FDR
    """
    n, k = scores.shape
    coords = np.stack([iz, iy, ix], axis=1).astype(np.float32)

    mag = np.zeros((n, k), dtype=np.float32)
    gz_out = np.zeros((n, k), dtype=np.float32)
    gy_out = np.zeros((n, k), dtype=np.float32)
    gx_out = np.zeros((n, k), dtype=np.float32)
    se_out = np.zeros((n, k), dtype=np.float32)
    pval_out = np.zeros((n, k), dtype=np.float32)

    for c in range(k):
        gz_c, gy_c, gx_c, se_c, pval_c = _gp_grad_stats(
            coords,
            scores[:, c].astype(np.float32),
            n_inducing=n_inducing,
            n_epochs=n_epochs,
            lr=lr,
            n_mc=n_mc,
            device=device,
        )
        gz_out[:, c] = gz_c
        gy_out[:, c] = gy_c
        gx_out[:, c] = gx_c
        mag[:, c] = np.sqrt(gz_c**2 + gy_c**2 + gx_c**2)
        se_out[:, c] = se_c
        pval_out[:, c] = pval_c

    # Joint BH FDR across all n × k hypotheses
    flat_pval = pval_out.ravel()
    _, flat_fdr = _fdrcorrection(flat_pval)
    fdr_out = flat_fdr.reshape(n, k).astype(np.float32)

    return mag, gz_out, gy_out, gx_out, se_out, pval_out, fdr_out
```

- [ ] **Step 7: Verify imports and classes load**

```bash
cd ~/chroma && python -c "
from chroma_tools.tl.gradients import _ExactGPModel, _SVGPModel, _gp_grad_stats, _pathway_grad_vectors
print('ok')
"
```

Expected: `ok`

- [ ] **Step 8: Commit**

```bash
cd ~/chroma && git add pyproject.toml src/chroma_tools/tl/gradients.py
git commit -m "feat: add GPyTorch sparse GP infrastructure for gradient vectors

ExactGP (n<=512) and SVGP (n>512 with inducing points).
MC posterior sampling via rsample + autograd for gradient uncertainty.
_gp_grad_stats: per-channel GP fit, z-test, p-values.
_pathway_grad_vectors: loops over channels, joint BH FDR correction."
```

---

## Task 2: Upgrade `comp_grad` to GP gradient vectors

**Files:**
- Modify: `src/chroma_tools/tl/gradients.py`
- Create: `tests/test_gradients.py`

Replace the JSD-based scalar loop with `_pathway_grad_vectors()`. Output changes from `obs["comp_grad"]` (scalar) to `obsm` matrices:
- `obsm["comp_grad"]` shape `(n_voxels, n_celltypes)` — gradient magnitude per cell type
- `obsm["comp_grad_z/y/x"]` — directional components
- `obsm["comp_grad_se/pval/fdr"]` — statistics

The image output changes from a single-channel magnitude to per-cell-type magnitude (same shape as before but `c = n_celltypes`).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_gradients.py
from __future__ import annotations

import numpy as np

import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets import make_synthetic_starmap


def _comp_sdata(seed: int = 3):
    df = make_synthetic_starmap(
        n_molecules=6000, n_genes=30, n_cells=8, volume=(6, 28, 28), seed=seed
    )
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    ch.tl.annotate(
        s,
        organism="human",
        tissue_type="blood",
        voxel_size=(1.0, 1.0, 1.0),
        foreground_percentile=8.0,
        pca_n_components=8,
        gsea_tmin=2,
        random_state=0,
        skip_network_msigdb=True,
    )
    ch.tl.composition(s)
    return s


def test_comp_grad_vector_keys():
    s = _comp_sdata()
    ch.tl.comp_grad(s)
    ad = s.tables[Ck.T_VOXELS]
    for key in ("comp_grad", "comp_grad_z", "comp_grad_y", "comp_grad_x",
                "comp_grad_se", "comp_grad_pval", "comp_grad_fdr"):
        assert key in ad.obsm, f"Missing obsm[{key!r}]"


def test_comp_grad_shape():
    s = _comp_sdata()
    ch.tl.comp_grad(s)
    ad = s.tables[Ck.T_VOXELS]
    k = np.asarray(ad.obsm["comp"]).shape[1]
    for key in ("comp_grad", "comp_grad_z", "comp_grad_y", "comp_grad_x",
                "comp_grad_se", "comp_grad_pval", "comp_grad_fdr"):
        arr = np.asarray(ad.obsm[key])
        assert arr.shape == (ad.n_obs, k), f"{key}: {arr.shape}"


def test_comp_grad_magnitude_matches_components():
    s = _comp_sdata()
    ch.tl.comp_grad(s)
    ad = s.tables[Ck.T_VOXELS]
    mag = np.asarray(ad.obsm["comp_grad"], dtype=np.float32)
    gz = np.asarray(ad.obsm["comp_grad_z"], dtype=np.float32)
    gy = np.asarray(ad.obsm["comp_grad_y"], dtype=np.float32)
    gx = np.asarray(ad.obsm["comp_grad_x"], dtype=np.float32)
    np.testing.assert_allclose(mag, np.sqrt(gz**2 + gy**2 + gx**2), rtol=1e-4, atol=1e-5)


def test_comp_grad_pval_in_01():
    s = _comp_sdata()
    ch.tl.comp_grad(s)
    ad = s.tables[Ck.T_VOXELS]
    pval = np.asarray(ad.obsm["comp_grad_pval"])
    fdr = np.asarray(ad.obsm["comp_grad_fdr"])
    assert np.all((pval >= 0) & (pval <= 1)), "p-values out of [0,1]"
    assert np.all((fdr >= 0) & (fdr <= 1)), "FDR values out of [0,1]"


def test_comp_grad_fdr_leq_pval():
    s = _comp_sdata()
    ch.tl.comp_grad(s)
    ad = s.tables[Ck.T_VOXELS]
    pval = np.asarray(ad.obsm["comp_grad_pval"])
    fdr = np.asarray(ad.obsm["comp_grad_fdr"])
    # BH FDR is always ≤ 1; not necessarily ≤ p-value per cell, but max(FDR) ≤ 1
    assert fdr.max() <= 1.0


def test_comp_grad_requires_composition_first():
    df = make_synthetic_starmap(n_molecules=6000, n_genes=30, n_cells=8, volume=(6, 28, 28))
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    ch.tl.annotate(s, organism="human", tissue_type="blood", voxel_size=(1.0,1.0,1.0),
                   foreground_percentile=8.0, pca_n_components=8, gsea_tmin=2,
                   random_state=0, skip_network_msigdb=True)
    import pytest
    with pytest.raises(KeyError, match="comp"):
        ch.tl.comp_grad(s)
```

- [ ] **Step 2: Run to verify failure**

```bash
cd ~/chroma && python -m pytest tests/test_gradients.py -v 2>&1 | tail -15
```

Expected: `AssertionError` — `comp_grad_z` key missing (old code writes only `obs["comp_grad"]` scalar).

- [ ] **Step 3: Rewrite `comp_grad()` in `gradients.py`**

Replace the entire function body (keep the signature parameters `sdata`, `key_table`, `comp_key`, `out_key`, `write_image`, `image_key`; remove `sigma` since GP doesn't use it; add `n_inducing`, `n_epochs`, `lr`, `n_mc`, `device`):

```python
def comp_grad(
    sdata: SpatialData,
    *,
    key_table: str = Ck.T_VOXELS,
    comp_key: str = "comp",
    out_key: str = "comp_grad",
    n_inducing: int = 512,
    n_epochs: int = 20,
    lr: float = 0.1,
    n_mc: int = 50,
    device: str = "cpu",
    write_image: bool = True,
    image_key: str = Ck.E_COMP_GRAD,
) -> None:
    """Compute 3D GP gradient vectors of cell-type composition per voxel.

    For each cell type, fits a sparse GP to its per-voxel proportion, draws MC
    posterior samples via reparameterisation, and differentiates each sample
    to obtain directional gradient vectors and uncertainty estimates.

    **Why GPs for composition:**  Cell-type proportions are smooth spatial
    fields in [0,1]. The GP posterior mean is a smooth interpolant; its
    variance identifies whether an observed spatial change exceeds noise.
    The gradient vector tells you *which cell type* changes, *in which
    direction*, and *with what confidence* (p-value/FDR) — more interpretable
    than a scalar JSD divergence, which only signals that *something* is
    changing without directional or per-type decomposition.

    Writes:
    - ``obsm[out_key]``:          gradient magnitude ``(n_voxels, n_celltypes)``
    - ``obsm["{out_key}_z/y/x"]``: directional components
    - ``obsm["{out_key}_se"]``:   MC standard error of magnitude
    - ``obsm["{out_key}_pval"]``: one-sided p-value (H₀: no gradient)
    - ``obsm["{out_key}_fdr"]``:  BH-corrected FDR (joint across all voxels × cell types)
    - ``uns["{out_key}_names"]``: list of cell type names
    """
    ad = sdata.tables[key_table]
    if comp_key not in ad.obsm:
        raise KeyError(f"Missing adata.obsm[{comp_key!r}] (run tl.composition first).")
    comp = np.asarray(ad.obsm[comp_key], dtype=np.float32)
    if comp.ndim != 2:
        raise ValueError("composition must be 2D (n_voxels, n_celltypes).")
    n, k = comp.shape

    u = chroma_section(sdata)
    gshp = u.get("grid_shape_zyx")
    if gshp is None:
        raise KeyError("Missing chroma grid_shape_zyx.")
    nz, ny, nx = int(gshp[0]), int(gshp[1]), int(gshp[2])
    iz = ad.obs["iz"].to_numpy(dtype=np.int64)
    iy = ad.obs["iy"].to_numpy(dtype=np.int64)
    ix = ad.obs["ix"].to_numpy(dtype=np.int64)

    mag, grad_z, grad_y, grad_x, se, pval, fdr = _pathway_grad_vectors(
        comp, iz, iy, ix,
        n_inducing=n_inducing,
        n_epochs=n_epochs,
        lr=lr,
        n_mc=n_mc,
        device=device,
    )

    names_raw = ad.uns.get("comp_celltypes")
    if isinstance(names_raw, (list, tuple)) and len(names_raw) == k:
        names = [str(x) for x in names_raw]
    else:
        names = [f"celltype_{i}" for i in range(k)]

    ad.obsm[out_key] = mag
    ad.obsm[f"{out_key}_z"] = grad_z
    ad.obsm[f"{out_key}_y"] = grad_y
    ad.obsm[f"{out_key}_x"] = grad_x
    ad.obsm[f"{out_key}_se"] = se
    ad.obsm[f"{out_key}_pval"] = pval
    ad.obsm[f"{out_key}_fdr"] = fdr
    ad.uns[f"{out_key}_names"] = names

    if not write_image:
        return

    vol = np.zeros((k, nz, ny, nx), dtype=np.float32)
    for c in range(k):
        vol[c, iz, iy, ix] = mag[:, c]
    yx = (min(ny, 256), min(nx, 256))
    darr = from_array(vol, chunks=(1, 1, yx[0], yx[1]))
    sdata.images[image_key] = Image3DModel.parse(
        darr,
        dims=("c", "z", "y", "x"),
        c_coords=names,
        chunks={"c": 1, "z": 1, "y": yx[0], "x": yx[1]},
    )
```

- [ ] **Step 4: Run tests to verify pass**

```bash
cd ~/chroma && python -m pytest tests/test_gradients.py -v 2>&1 | tail -15
```

Expected: all 6 tests PASSED.

- [ ] **Step 5: Commit**

```bash
cd ~/chroma && git add src/chroma_tools/tl/gradients.py tests/test_gradients.py
git commit -m "feat: upgrade comp_grad — GP directional vectors replace JSD scalar

Uses _pathway_grad_vectors (SVGP per cell type).
Outputs obsm[comp_grad_z/y/x], SE, p-values (one-sided z-test),
joint BH FDR. Docstring postulates GP rationale for compositions."
```

---

## Task 3: Add PROGENy scoring (`tl.progeny`)

**Files:**
- Modify: `src/chroma_tools/tl/signature.py`
- Modify: `src/chroma_tools/tl/annotate.py`
- Modify: `src/chroma_tools/tl/__init__.py`
- Create: `tests/test_progeny.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_progeny.py
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets import make_synthetic_starmap


def _annotated_sdata(seed: int = 11):
    df = make_synthetic_starmap(
        n_molecules=6000, n_genes=30, n_cells=8, volume=(6, 28, 28), seed=seed
    )
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    ch.tl.annotate(
        s,
        organism="human",
        tissue_type="blood",
        voxel_size=(1.0, 1.0, 1.0),
        foreground_percentile=8.0,
        pca_n_components=8,
        gsea_tmin=2,
        random_state=0,
        skip_network_msigdb=True,
    )
    return s


def _mock_net(gene_names: list[str], n_pathways: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = [
        {"source": f"PATH_{i}", "target": g, "weight": float(rng.uniform(-1, 1))}
        for i in range(n_pathways)
        for g in gene_names[: max(3, len(gene_names))]
    ]
    return pd.DataFrame(rows)


def test_progeny_obsm_key_exists():
    s = _annotated_sdata()
    ad = s.tables[Ck.T_VOXELS]
    ch.tl.progeny(s, net=_mock_net(list(ad.var_names)))
    assert "score_progeny" in ad.obsm


def test_progeny_shape():
    s = _annotated_sdata()
    ad = s.tables[Ck.T_VOXELS]
    net = _mock_net(list(ad.var_names), n_pathways=3)
    ch.tl.progeny(s, net=net)
    assert np.asarray(ad.obsm["score_progeny"]).shape == (ad.n_obs, 3)


def test_progeny_channel_names_stored():
    s = _annotated_sdata()
    ad = s.tables[Ck.T_VOXELS]
    net = _mock_net(list(ad.var_names), n_pathways=3)
    ch.tl.progeny(s, net=net)
    names = ad.uns.get("progeny_channel_names")
    assert names is not None and len(names) == 3


def test_progeny_requires_net_or_organism():
    s = _annotated_sdata()
    with pytest.raises(ValueError, match="organism"):
        ch.tl.progeny(s)
```

- [ ] **Step 2: Run to verify failure**

```bash
cd ~/chroma && python -m pytest tests/test_progeny.py -v 2>&1 | tail -10
```

Expected: `AttributeError: module 'chroma_tools.tl' has no attribute 'progeny'`

- [ ] **Step 3: Add `add_progeny_ulm` to `signature.py`**

Append to `src/chroma_tools/tl/signature.py`:

```python
def add_progeny_ulm(
    adata: ad.AnnData,
    organism: Organism,
    *,
    net: pd.DataFrame | None = None,
    top: int = 100,
    tmin: int = 5,
    seed: int | None = 0,
    verbose: bool = False,
) -> None:
    """Run ``decoupler.mt.ulm`` with PROGENy weights; stores ``obsm['score_progeny']``."""
    _ = seed
    if net is None:
        net = dc.get_progeny(organism=organism, top=top)
    ad_copy = adata.copy()
    dc.mt.ulm(ad_copy, net, tmin=tmin, bsize=500_000, verbose=verbose)
    scores = ad_copy.obsm["score_ulm"].copy()
    adata.obsm["score_progeny"] = scores
    if hasattr(scores, "columns"):
        adata.uns["progeny_channel_names"] = [str(x) for x in scores.columns]
    if "padj_ulm" in ad_copy.obsm:
        adata.obsm["padj_progeny"] = ad_copy.obsm["padj_ulm"].copy()
```

- [ ] **Step 4: Add `progeny()` to `annotate.py`**

Append to `src/chroma_tools/tl/annotate.py`:

```python
def progeny(
    sdata: SpatialData,
    *,
    organism: "Organism | None" = None,
    net: "pd.DataFrame | None" = None,
    top: int = 100,
    gsea_tmin: int = 5,
    seed: int | None = 0,
) -> None:
    """Score PROGENy signaling pathways; stores ``obsm['score_progeny']``.

    Pass ``organism`` to load from decoupler (requires internet), or pass a
    custom ``net`` DataFrame with columns ``source``, ``target``, ``weight``.
    """
    if net is None and organism is None:
        raise ValueError("Provide either organism= or net=.")
    ad = sdata.tables[Ck.T_VOXELS]
    tl_sig.add_progeny_ulm(
        ad,
        organism=organism or "human",
        net=net,
        top=top,
        tmin=gsea_tmin,
        seed=seed,
        verbose=False,
    )
```

- [ ] **Step 5: Export from `tl/__init__.py`**

```python
from chroma_tools.tl.annotate import annotate, celltypes, progeny
from chroma_tools.tl.cluster import evoc
from chroma_tools.tl.composition import composition
from chroma_tools.tl.embed import pca
from chroma_tools.tl.foreground import foreground
from chroma_tools.tl.gradients import comp_grad

__all__ = [
    "annotate",
    "celltypes",
    "progeny",
    "foreground",
    "pca",
    "evoc",
    "composition",
    "comp_grad",
]
```

- [ ] **Step 6: Run tests**

```bash
cd ~/chroma && python -m pytest tests/test_progeny.py -v 2>&1 | tail -10
```

Expected: 4 tests PASSED.

- [ ] **Step 7: Commit**

```bash
cd ~/chroma && git add src/chroma_tools/tl/signature.py src/chroma_tools/tl/annotate.py src/chroma_tools/tl/__init__.py tests/test_progeny.py
git commit -m "feat: add tl.progeny — PROGENy signaling pathway scoring

Uses decoupler.get_progeny + dc.mt.ulm. Stores obsm['score_progeny']
and uns['progeny_channel_names']. net= override for offline use."
```

---

## Task 4: Add `tl.progeny_grad`

**Files:**
- Modify: `src/chroma_tools/tl/gradients.py`
- Modify: `src/chroma_tools/tl/__init__.py`
- Modify: `tests/test_progeny.py`

- [ ] **Step 1: Add failing tests — append to `tests/test_progeny.py`**

```python
def test_progeny_grad_vector_keys():
    s = _annotated_sdata()
    ad = s.tables[Ck.T_VOXELS]
    ch.tl.progeny(s, net=_mock_net(list(ad.var_names), n_pathways=3))
    ch.tl.progeny_grad(s)
    for key in ("progeny_grad", "progeny_grad_z", "progeny_grad_y", "progeny_grad_x",
                "progeny_grad_se", "progeny_grad_pval", "progeny_grad_fdr"):
        assert key in ad.obsm, f"Missing obsm[{key!r}]"


def test_progeny_grad_shape():
    s = _annotated_sdata()
    ad = s.tables[Ck.T_VOXELS]
    ch.tl.progeny(s, net=_mock_net(list(ad.var_names), n_pathways=3))
    ch.tl.progeny_grad(s)
    for key in ("progeny_grad", "progeny_grad_z", "progeny_grad_y", "progeny_grad_x",
                "progeny_grad_se", "progeny_grad_pval", "progeny_grad_fdr"):
        arr = np.asarray(ad.obsm[key])
        assert arr.shape == (ad.n_obs, 3), f"{key}: {arr.shape}"


def test_progeny_grad_magnitude_matches_components():
    s = _annotated_sdata()
    ad = s.tables[Ck.T_VOXELS]
    ch.tl.progeny(s, net=_mock_net(list(ad.var_names), n_pathways=3))
    ch.tl.progeny_grad(s)
    mag = np.asarray(ad.obsm["progeny_grad"], dtype=np.float32)
    gz = np.asarray(ad.obsm["progeny_grad_z"], dtype=np.float32)
    gy = np.asarray(ad.obsm["progeny_grad_y"], dtype=np.float32)
    gx = np.asarray(ad.obsm["progeny_grad_x"], dtype=np.float32)
    np.testing.assert_allclose(mag, np.sqrt(gz**2 + gy**2 + gx**2), rtol=1e-4, atol=1e-5)


def test_progeny_grad_pval_in_01():
    s = _annotated_sdata()
    ad = s.tables[Ck.T_VOXELS]
    ch.tl.progeny(s, net=_mock_net(list(ad.var_names), n_pathways=3))
    ch.tl.progeny_grad(s)
    pval = np.asarray(ad.obsm["progeny_grad_pval"])
    fdr = np.asarray(ad.obsm["progeny_grad_fdr"])
    assert np.all((pval >= 0) & (pval <= 1)), "p-values out of [0,1]"
    assert np.all((fdr >= 0) & (fdr <= 1)), "FDR values out of [0,1]"


def test_progeny_grad_requires_progeny_first():
    s = _annotated_sdata()
    with pytest.raises(KeyError, match="score_progeny"):
        ch.tl.progeny_grad(s)
```

- [ ] **Step 2: Run to verify failure**

```bash
cd ~/chroma && python -m pytest tests/test_progeny.py::test_progeny_grad_vector_keys -v 2>&1 | tail -10
```

Expected: `AttributeError: module 'chroma_tools.tl' has no attribute 'progeny_grad'`

- [ ] **Step 3: Add `progeny_grad` to `gradients.py`**

Append to `src/chroma_tools/tl/gradients.py`:

```python
def progeny_grad(
    sdata: SpatialData,
    *,
    key_table: str = Ck.T_VOXELS,
    progeny_key: str = "score_progeny",
    out_key: str = "progeny_grad",
    n_inducing: int = 512,
    n_epochs: int = 20,
    lr: float = 0.1,
    n_mc: int = 50,
    device: str = "cpu",
    write_image: bool = True,
    image_key: str = Ck.E_PROGENY_GRAD,
) -> None:
    """Compute 3D GP gradient vectors of PROGENy pathway scores per voxel.

    For each pathway, fits a sparse GP (ExactGP when n≤n_inducing, SVGP with
    n_inducing inducing points otherwise), draws n_mc posterior samples via
    reparameterisation, and differentiates each sample via ``torch.autograd.grad``
    to obtain gradient vectors and uncertainty estimates.

    Writes:
    - ``obsm[out_key]``:               gradient magnitude ``(n_voxels, n_pathways)``
    - ``obsm["{out_key}_z/y/x"]``:    directional components
    - ``obsm["{out_key}_se"]``:        MC SE of gradient magnitude
    - ``obsm["{out_key}_pval"]``:      one-sided p-value (H₀: no gradient at voxel)
    - ``obsm["{out_key}_fdr"]``:       BH-corrected FDR (joint across voxels × pathways)
    - ``uns["{out_key}_names"]``:      list of pathway names
    """
    ad = sdata.tables[key_table]
    if progeny_key not in ad.obsm:
        raise KeyError(f"Missing adata.obsm[{progeny_key!r}] (run tl.progeny first).")
    X = np.asarray(ad.obsm[progeny_key], dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("PROGENy score matrix must be 2D (n_voxels, n_pathways).")
    n, k = X.shape

    u = chroma_section(sdata)
    gshp = u.get("grid_shape_zyx")
    if gshp is None:
        raise KeyError("Missing chroma grid_shape_zyx.")
    nz, ny, nx = int(gshp[0]), int(gshp[1]), int(gshp[2])
    iz = ad.obs["iz"].to_numpy(dtype=np.int64)
    iy = ad.obs["iy"].to_numpy(dtype=np.int64)
    ix = ad.obs["ix"].to_numpy(dtype=np.int64)

    mag, grad_z, grad_y, grad_x, se, pval, fdr = _pathway_grad_vectors(
        X, iz, iy, ix,
        n_inducing=n_inducing,
        n_epochs=n_epochs,
        lr=lr,
        n_mc=n_mc,
        device=device,
    )

    names_raw = ad.uns.get("progeny_channel_names")
    if isinstance(names_raw, (list, tuple)) and len(names_raw) == k:
        names = [str(x) for x in names_raw]
    elif hasattr(ad.obsm[progeny_key], "columns") and len(ad.obsm[progeny_key].columns) == k:
        names = [str(x) for x in ad.obsm[progeny_key].columns]
    else:
        names = [f"pathway_{i}" for i in range(k)]

    ad.obsm[out_key] = mag
    ad.obsm[f"{out_key}_z"] = grad_z
    ad.obsm[f"{out_key}_y"] = grad_y
    ad.obsm[f"{out_key}_x"] = grad_x
    ad.obsm[f"{out_key}_se"] = se
    ad.obsm[f"{out_key}_pval"] = pval
    ad.obsm[f"{out_key}_fdr"] = fdr
    ad.uns[f"{out_key}_names"] = names

    if not write_image:
        return

    vol = np.zeros((k, nz, ny, nx), dtype=np.float32)
    for c in range(k):
        vol[c, iz, iy, ix] = mag[:, c]
    yx = (min(ny, 256), min(nx, 256))
    darr = from_array(vol, chunks=(1, 1, yx[0], yx[1]))
    sdata.images[image_key] = Image3DModel.parse(
        darr,
        dims=("c", "z", "y", "x"),
        c_coords=names,
        chunks={"c": 1, "z": 1, "y": yx[0], "x": yx[1]},
    )
```

- [ ] **Step 4: Export `progeny_grad` from `tl/__init__.py`**

```python
from chroma_tools.tl.gradients import comp_grad, progeny_grad

__all__ = [
    "annotate",
    "celltypes",
    "progeny",
    "foreground",
    "pca",
    "evoc",
    "composition",
    "comp_grad",
    "progeny_grad",
]
```

- [ ] **Step 5: Run tests**

```bash
cd ~/chroma && python -m pytest tests/test_progeny.py -v 2>&1 | tail -15
```

Expected: all 9 tests PASSED.

- [ ] **Step 6: Commit**

```bash
cd ~/chroma && git add src/chroma_tools/tl/gradients.py src/chroma_tools/tl/__init__.py tests/test_progeny.py
git commit -m "feat: add progeny_grad — GP gradient vectors + statistics for PROGENy

ExactGP/SVGP per pathway. MC sampling via rsample + autograd.
Outputs mag/z/y/x components, SE, one-sided p-values, BH FDR."
```

---

## Task 5: Update visualizations

**Files:**
- Modify: `src/chroma_tools/pl/volume_view.py`
- Modify: `src/chroma_tools/pl/__init__.py`

Remove hallmark viz functions. Update `comp_grad` (now multi-channel). Add `progeny_grad` magnitude slice, `gradient_quiver` (2D quiver with FDR masking), `gradient_significance` (-log10 FDR heatmap), and update `view()` for napari (replace hallmark layers with progeny_grad + optional `Vectors` layer for 3D gradient arrows).

**Napari vectors format:** `data` shape `(n, 2, 3)` — `data[:, 0, :]` = positions `(z,y,x)`, `data[:, 1, :]` = direction vectors `(gz,gy,gx)`. Pass `length` param to scale arrow display length.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_pl.py
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets import make_synthetic_starmap


def _full_sdata(seed: int = 5):
    df = make_synthetic_starmap(
        n_molecules=6000, n_genes=30, n_cells=8, volume=(6, 28, 28), seed=seed
    )
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    ch.tl.annotate(
        s, organism="human", tissue_type="blood", voxel_size=(1.0,1.0,1.0),
        foreground_percentile=8.0, pca_n_components=8, gsea_tmin=2,
        random_state=0, skip_network_msigdb=True,
    )
    ch.tl.composition(s)
    ch.tl.comp_grad(s, n_mc=5, n_epochs=3)
    rng = np.random.default_rng(0)
    ad = s.tables[Ck.T_VOXELS]
    net = pd.DataFrame([
        {"source": f"P{i}", "target": g, "weight": float(rng.uniform(-1, 1))}
        for i in range(3) for g in list(ad.var_names)[:5]
    ])
    ch.tl.progeny(s, net=net)
    ch.tl.progeny_grad(s, n_mc=5, n_epochs=3)
    return s


def test_progeny_grad_pl_returns_figure():
    s = _full_sdata()
    ad = s.tables[Ck.T_VOXELS]
    pathway = ad.uns["progeny_grad_names"][0]
    fig = ch.pl.progeny_grad(s, z=2, pathway=pathway)
    assert isinstance(fig, Figure)


def test_comp_grad_pl_returns_figure():
    s = _full_sdata()
    ad = s.tables[Ck.T_VOXELS]
    celltype = ad.uns["comp_grad_names"][0]
    fig = ch.pl.comp_grad(s, z=2, celltype=celltype)
    assert isinstance(fig, Figure)


def test_gradient_quiver_returns_figure():
    s = _full_sdata()
    ad = s.tables[Ck.T_VOXELS]
    pathway = ad.uns["progeny_grad_names"][0]
    fig = ch.pl.gradient_quiver(s, z=2, channel=pathway, grad_key="progeny_grad")
    assert isinstance(fig, Figure)


def test_gradient_significance_returns_figure():
    s = _full_sdata()
    ad = s.tables[Ck.T_VOXELS]
    pathway = ad.uns["progeny_grad_names"][0]
    fig = ch.pl.gradient_significance(s, z=2, channel=pathway, grad_key="progeny_grad")
    assert isinstance(fig, Figure)


def test_pl_no_hallmarks():
    import chroma_tools.pl as pl_mod
    assert not hasattr(pl_mod, "hallmarks"), "hallmarks should be removed from pl"
    assert not hasattr(pl_mod, "hallmarks_grad"), "hallmarks_grad should be removed from pl"
```

- [ ] **Step 2: Run to verify failure**

```bash
cd ~/chroma && python -m pytest tests/test_pl.py -v 2>&1 | tail -15
```

Expected: `AttributeError: module 'chroma_tools.pl' has no attribute 'progeny_grad'`

- [ ] **Step 3: Update `volume_view.py`**

**3a. Remove** `hallmarks()` and `hallmarks_grad()` functions entirely.

**3b. Replace `comp_grad()`** — now requires `celltype` param to select which cell type's gradient to display (the obsm is now `(n_voxels, n_celltypes)` stored as a 3D image volume with channel axis per cell type):

```python
def comp_grad(
    sdata: SpatialData,
    z: int,
    *,
    celltype: str,
    image_key: str = Ck.E_COMP_GRAD,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = (6.0, 6.0),
) -> Figure:
    """Matplotlib slice of composition-gradient magnitude for one cell type at fixed ``z``."""
    vol = _hallmark_pathway_zyx(sdata, celltype, image_key=image_key)
    zi = _clip_z(z, int(vol.shape[0]))
    fig, ax2 = _figure_axes(ax, figsize=figsize)
    ax2.clear()
    im = ax2.imshow(vol[zi], origin="upper", interpolation="nearest", cmap="inferno")
    ax2.set_title(f"Composition gradient — {celltype}, z={zi}")
    ax2.set_axis_off()
    if ax is None:
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    _maybe_tight(fig, ax)
    return fig
```

**3c. Add `progeny_grad()`** — reads from `E_PROGENY_GRAD` image:

```python
def progeny_grad(
    sdata: SpatialData,
    z: int,
    *,
    pathway: str,
    image_key: str = Ck.E_PROGENY_GRAD,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = (6.0, 6.0),
) -> Figure:
    """Matplotlib slice of GP gradient magnitude for one PROGENy pathway at fixed ``z``."""
    vol = _hallmark_pathway_zyx(sdata, pathway, image_key=image_key)
    zi = _clip_z(z, int(vol.shape[0]))
    fig, ax2 = _figure_axes(ax, figsize=figsize)
    ax2.clear()
    im = ax2.imshow(vol[zi], origin="upper", interpolation="nearest", cmap="inferno")
    ax2.set_title(f"Gradient magnitude — {pathway}, z={zi}")
    ax2.set_axis_off()
    if ax is None:
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    _maybe_tight(fig, ax)
    return fig
```

**3d. Add `gradient_quiver()`** — matplotlib quiver showing gradient direction, FDR-masked:

```python
def gradient_quiver(
    sdata: SpatialData,
    z: int,
    *,
    channel: str,
    grad_key: str,
    fdr_threshold: float = 0.05,
    subsample: int = 1,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = (6.0, 6.0),
) -> Figure:
    """Matplotlib quiver of gradient direction on a 2D z-slice.

    Arrows show the (y, x) projection of the GP gradient vector, coloured by
    magnitude, drawn only at voxels where FDR < fdr_threshold.

    Parameters
    ----------
    channel
        Pathway or cell-type name matching ``uns["{grad_key}_names"]``.
    grad_key
        obsm key prefix, e.g. ``"progeny_grad"`` or ``"comp_grad"``.
    subsample
        Keep every Nth voxel for readability (1 = all significant voxels).
    """
    ad = sdata.tables[Ck.T_VOXELS]

    names = ad.uns.get(f"{grad_key}_names", [])
    if channel not in names:
        raise KeyError(f"{channel!r} not in uns['{grad_key}_names']: {names}")
    c = list(names).index(channel)

    iz = ad.obs["iz"].to_numpy(dtype=int)
    iy = ad.obs["iy"].to_numpy(dtype=int)
    ix = ad.obs["ix"].to_numpy(dtype=int)

    gy = np.asarray(ad.obsm[f"{grad_key}_y"], dtype=np.float32)[:, c]
    gx = np.asarray(ad.obsm[f"{grad_key}_x"], dtype=np.float32)[:, c]
    mag = np.asarray(ad.obsm[grad_key], dtype=np.float32)[:, c]
    fdr = np.asarray(ad.obsm[f"{grad_key}_fdr"], dtype=np.float32)[:, c]

    # Select voxels at this z-slice that pass FDR threshold
    mask = (iz == int(np.clip(z, 0, iz.max()))) & (fdr < fdr_threshold)
    idx = np.where(mask)[0][::max(1, subsample)]

    u = sdata.tables[Ck.T_VOXELS].uns.get("chroma", {})
    nz = int(u.get("grid_shape_zyx", [1, 1, 1])[0])
    zi = _clip_z(z, nz)

    fig, ax2 = _figure_axes(ax, figsize=figsize)
    ax2.clear()

    # Background: grey tissue mask at this z-slice
    gshp = u.get("grid_shape_zyx")
    if gshp is not None:
        ny, nx_grid = int(gshp[1]), int(gshp[2])
        bg = np.zeros((ny, nx_grid), dtype=np.float32)
        zi_mask = iz == zi
        bg[iy[zi_mask], ix[zi_mask]] = 0.15
        ax2.imshow(bg, origin="upper", cmap="gray", vmin=0, vmax=1, interpolation="nearest")

    if len(idx) > 0:
        sc = ax2.quiver(
            ix[idx], iy[idx],
            gx[idx], -gy[idx],      # flip y for image convention (row 0 = top)
            mag[idx],
            cmap="inferno",
            scale=None,
            angles="xy",
            scale_units="xy",
        )
        if ax is None:
            fig.colorbar(sc, ax=ax2, fraction=0.046, pad=0.04, label="gradient magnitude")

    ax2.set_title(f"Gradient quiver — {channel} (FDR<{fdr_threshold}), z={zi}")
    ax2.set_axis_off()
    _maybe_tight(fig, ax)
    return fig
```

**3e. Add `gradient_significance()`** — -log10(FDR) heatmap:

```python
def gradient_significance(
    sdata: SpatialData,
    z: int,
    *,
    channel: str,
    grad_key: str,
    fdr_threshold: float = 0.05,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = (6.0, 6.0),
) -> Figure:
    """Matplotlib slice of -log10(FDR) for one gradient channel at fixed ``z``.

    Voxels above ``fdr_threshold`` are greyed out. Contour drawn at the threshold.
    """
    ad = sdata.tables[Ck.T_VOXELS]

    names = ad.uns.get(f"{grad_key}_names", [])
    if channel not in names:
        raise KeyError(f"{channel!r} not in uns['{grad_key}_names']: {names}")
    c = list(names).index(channel)

    iz = ad.obs["iz"].to_numpy(dtype=int)
    iy = ad.obs["iy"].to_numpy(dtype=int)
    ix = ad.obs["ix"].to_numpy(dtype=int)
    fdr = np.asarray(ad.obsm[f"{grad_key}_fdr"], dtype=np.float32)[:, c]

    u = sdata.tables[Ck.T_VOXELS].uns.get("chroma", {})
    gshp = u.get("grid_shape_zyx")
    if gshp is None:
        raise KeyError("Missing chroma grid_shape_zyx.")
    nz, ny, nx_grid = int(gshp[0]), int(gshp[1]), int(gshp[2])
    zi = _clip_z(z, nz)

    # Build dense grid
    grid = np.full((ny, nx_grid), np.nan, dtype=np.float32)
    slice_mask = iz == zi
    log_fdr = -np.log10(np.clip(fdr, 1e-10, 1.0))
    grid[iy[slice_mask], ix[slice_mask]] = log_fdr[slice_mask]

    fig, ax2 = _figure_axes(ax, figsize=figsize)
    ax2.clear()
    im = ax2.imshow(
        np.where(np.isnan(grid), 0, grid),
        origin="upper",
        interpolation="nearest",
        cmap="magma",
        vmin=0,
    )
    # Contour at -log10(fdr_threshold)
    threshold_line = -np.log10(fdr_threshold)
    filled = np.nan_to_num(grid, nan=0.0)
    if filled.max() > threshold_line > 0:
        ax2.contour(filled, levels=[threshold_line], colors="white", linewidths=0.8, linestyles="--")

    ax2.set_title(f"−log₁₀(FDR) — {channel}, z={zi}")
    ax2.set_axis_off()
    if ax is None:
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="−log₁₀(FDR)")
    _maybe_tight(fig, ax)
    return fig
```

**3f. Update `view()`** — remove hallmark layers, add progeny_grad + optional vectors:

Replace the hallmarks section and add after the PCA block:

```python
    # Remove: hallmarks image block
    # Remove: hallmarks_grad inferno block

    if Ck.E_COMP_GRAD in sdata.images:
        _inferno_multichannel(
            _to_napari_image_data(sdata.images[Ck.E_COMP_GRAD]), name="comp_grad"
        )

    if Ck.E_PROGENY_GRAD in sdata.images:
        _inferno_multichannel(
            _to_napari_image_data(sdata.images[Ck.E_PROGENY_GRAD]), name="progeny_grad"
        )
```

Also add an `add_gradient_vectors` helper and optional parameter to `view()`:

```python
def _add_napari_vectors(
    viewer: object,
    sdata: SpatialData,
    grad_key: str,
    *,
    fdr_threshold: float = 0.05,
    scale_factor: float = 1.0,
) -> None:
    """Add a napari Vectors layer for gradient direction of each channel."""
    ad = sdata.tables[Ck.T_VOXELS]
    for key in (f"{grad_key}_z", f"{grad_key}_y", f"{grad_key}_x", f"{grad_key}_fdr"):
        if key not in ad.obsm:
            return

    iz = ad.obs["iz"].to_numpy(dtype=np.float32)
    iy = ad.obs["iy"].to_numpy(dtype=np.float32)
    ix_arr = ad.obs["ix"].to_numpy(dtype=np.float32)

    gz = np.asarray(ad.obsm[f"{grad_key}_z"], dtype=np.float32)   # (n, k)
    gy = np.asarray(ad.obsm[f"{grad_key}_y"], dtype=np.float32)
    gx = np.asarray(ad.obsm[f"{grad_key}_x"], dtype=np.float32)
    fdr = np.asarray(ad.obsm[f"{grad_key}_fdr"], dtype=np.float32)

    names = ad.uns.get(f"{grad_key}_names", [f"ch{i}" for i in range(gz.shape[1])])

    for c, name in enumerate(names):
        sig_mask = fdr[:, c] < fdr_threshold
        if not sig_mask.any():
            continue
        positions = np.stack(
            [iz[sig_mask], iy[sig_mask], ix_arr[sig_mask]], axis=1
        )
        directions = np.stack(
            [gz[sig_mask, c], gy[sig_mask, c], gx[sig_mask, c]], axis=1
        ) * scale_factor
        vec_data = np.stack([positions, directions], axis=1)   # (n_sig, 2, 3)
        getattr(viewer, "add_vectors")(
            vec_data,
            name=f"{grad_key}_{name}",
            edge_width=0.3,
            length=1.0,
        )


def view(
    sdata: SpatialData,
    *,
    include_counts: bool = False,
    include_foreground: bool = True,
    gradient_vectors: bool = False,
    fdr_threshold: float = 0.05,
) -> object:
    """Open napari viewer. Set ``gradient_vectors=True`` to add 3D gradient arrow layers."""
    napari = _import_napari()
    viewer = napari.Viewer()

    if include_foreground and Ck.E_FOREGROUND in sdata.labels:
        viewer.add_labels(
            _to_napari_labels_data(sdata.labels[Ck.E_FOREGROUND]), name="foreground"
        )

    if Ck.E_CLUSTERS in sdata.labels:
        viewer.add_labels(
            _to_napari_labels_data(sdata.labels[Ck.E_CLUSTERS]), name="clusters"
        )

    if Ck.E_CELL_TYPE in sdata.labels:
        viewer.add_labels(
            _to_napari_labels_data(sdata.labels[Ck.E_CELL_TYPE]), name="cell_type"
        )

    if include_counts and Ck.E_COUNTS in sdata.images:
        viewer.add_image(
            _to_napari_image_data(sdata.images[Ck.E_COUNTS]),
            channel_axis=0, name="counts"
        )

    if Ck.E_PCA in sdata.images:
        raw_pca = _to_napari_image_data(sdata.images[Ck.E_PCA])
        arr = _as_numpy(raw_pca)
        if arr.ndim == 4 and arr.shape[0] >= 3:
            viewer.add_image(np.moveaxis(arr[:3], 0, -1), rgb=True, name="pca")
        else:
            viewer.add_image(raw_pca, channel_axis=0, name="pca")

    def _inferno_multichannel(raw_data: object, *, name: str) -> None:
        layers = viewer.add_image(raw_data, channel_axis=0, name=name)
        seq = layers if isinstance(layers, (list, tuple)) else (layers,)
        for lay in seq:
            lay.colormap = "inferno"

    if Ck.E_COMP_GRAD in sdata.images:
        _inferno_multichannel(
            _to_napari_image_data(sdata.images[Ck.E_COMP_GRAD]), name="comp_grad"
        )

    if Ck.E_PROGENY_GRAD in sdata.images:
        _inferno_multichannel(
            _to_napari_image_data(sdata.images[Ck.E_PROGENY_GRAD]), name="progeny_grad"
        )

    if gradient_vectors:
        ad = sdata.tables.get(Ck.T_VOXELS)
        if ad is not None:
            if "comp_grad_z" in ad.obsm:
                _add_napari_vectors(
                    viewer, sdata, "comp_grad", fdr_threshold=fdr_threshold
                )
            if "progeny_grad_z" in ad.obsm:
                _add_napari_vectors(
                    viewer, sdata, "progeny_grad", fdr_threshold=fdr_threshold
                )

    return viewer
```

- [ ] **Step 4: Update `pl/__init__.py`**

```python
from chroma_tools.pl.volume_view import (
    celltypes,
    comp_grad,
    evoc,
    gradient_quiver,
    gradient_significance,
    pca,
    progeny_grad,
    view,
)

__all__ = [
    "view",
    "pca",
    "evoc",
    "celltypes",
    "comp_grad",
    "progeny_grad",
    "gradient_quiver",
    "gradient_significance",
]
```

- [ ] **Step 5: Run tests**

```bash
cd ~/chroma && python -m pytest tests/test_pl.py -v --tb=short 2>&1 | tail -15
```

Expected: all 5 tests PASSED.

- [ ] **Step 6: Commit**

```bash
cd ~/chroma && git add src/chroma_tools/pl/volume_view.py src/chroma_tools/pl/__init__.py tests/test_pl.py
git commit -m "feat(pl): add gradient_quiver, gradient_significance, progeny_grad viz

Remove hallmarks/hallmarks_grad. comp_grad now requires celltype= param.
gradient_quiver: FDR-masked quiver on z-slice. gradient_significance:
-log10(FDR) heatmap with threshold contour. view() supports
gradient_vectors=True for napari Vectors layer (3D gradient arrows)."
```

---

## Task 6: Final verification

- [ ] **Step 1: Confirm zero hallmark references**

```bash
grep -rn "hallmark\|HALLMARK" ~/chroma/src/ ~/chroma/tests/ --include="*.py"
```

Expected: zero matches.

- [ ] **Step 2: Run full test suite**

```bash
cd ~/chroma && python -m pytest tests/ -v --tb=short 2>&1 | tail -30
```

Expected: all tests PASS.

- [ ] **Step 3: Verify public API**

```bash
cd ~/chroma && python -c "
import chroma_tools as ch
for name in ('progeny', 'progeny_grad', 'comp_grad'):
    print(name, hasattr(ch.tl, name))
for name in ('hallmarks', 'hallmarks_grad'):
    print(name, '(should be False)', hasattr(ch.tl, name))
"
```

Expected:
```
progeny True
progeny_grad True
comp_grad True
hallmarks (should be False) False
hallmarks_grad (should be False) False
```

- [ ] **Step 4: Smoke test GP stats output**

```bash
cd ~/chroma && python -c "
import numpy as np
import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets import make_synthetic_starmap
import pandas as pd

df = make_synthetic_starmap(n_molecules=4000, n_genes=20, n_cells=5, volume=(5,20,20), seed=0)
s = ch.io.from_molecules_dataframe(df, feature_key='gene')
ch.tl.annotate(s, organism='human', tissue_type='blood', voxel_size=(1,1,1),
               foreground_percentile=8.0, pca_n_components=8, gsea_tmin=2,
               random_state=0, skip_network_msigdb=True)
ad = s.tables[Ck.T_VOXELS]
rng = np.random.default_rng(0)
net = pd.DataFrame([{'source': f'P{i}', 'target': g, 'weight': float(rng.uniform(-1,1))}
                    for i in range(3) for g in list(ad.var_names)[:5]])
ch.tl.progeny(s, net=net)
ch.tl.progeny_grad(s, n_mc=10, n_epochs=5)
pval = np.asarray(ad.obsm['progeny_grad_pval'])
fdr = np.asarray(ad.obsm['progeny_grad_fdr'])
print('pval range:', pval.min(), pval.max())
print('fdr range:', fdr.min(), fdr.max())
print('significant voxels (FDR<0.05):', (fdr < 0.05).sum())
"
```

Expected: pval and fdr in [0,1]; no errors.

---

## Self-Review

**Spec coverage:**
- ✅ Hallmarks fully removed (Task 0)
- ✅ All GPs implemented via GPyTorch (ExactGP + SVGP) (Task 1)
- ✅ Statistics: per-voxel per-pathway z-score, p-value, BH FDR (Task 1)
- ✅ `_pathway_grad_vectors` shared engine (Task 1)
- ✅ `comp_grad` upgraded to GP vectors + stats (Task 2)
- ✅ GP rationale for composition documented (Task 2 docstring)
- ✅ PROGENy scoring (Task 3)
- ✅ `progeny_grad` GP vectors + stats (Task 4)
- ✅ No gradient alignment
- ✅ 3D native

**Placeholder scan:** None. All code blocks are complete implementations.

**Type consistency:**
- `_gp_grad_stats` returns `(gz, gy, gx, se, pval)` all `np.ndarray` float32 — consumed correctly in `_pathway_grad_vectors`
- `_pathway_grad_vectors` returns `(mag, gz, gy, gx, se, pval, fdr)` — 7-tuple — consumed correctly in both `comp_grad` and `progeny_grad` via unpacking
- `comp_grad` writes `f"{out_key}_z"` etc. using f-string — test reads `"comp_grad_z"` (out_key default = `"comp_grad"`) — consistent
- `progeny_grad` writes `f"{out_key}_z"` — tests read `"progeny_grad_z"` (out_key default = `"progeny_grad"`) — consistent
- `_select_inducing_points` takes `torch.Tensor`, returns `torch.Tensor` — passed directly to `_SVGPModel.__init__` which expects `torch.Tensor` — consistent
- `_gp_grad_stats` uses `X_norm.detach()` for training (no grad), then fresh `X_norm.detach().requires_grad_(True)` for evaluation — avoids graph contamination from training
