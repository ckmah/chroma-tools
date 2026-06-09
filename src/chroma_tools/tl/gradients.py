from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from dask.array import from_array
from scipy.stats import norm
from spatialdata import SpatialData
from spatialdata.models import Image3DModel
from statsmodels.stats.multitest import fdrcorrection

from chroma_tools import _constants as Ck
from chroma_tools._sdata_attrs import chroma_section

if TYPE_CHECKING:
    import anndata as ad_t
    import torch as torch_t

# ---------------------------------------------------------------------------
# Helpers retained for backward compatibility with tests that call them directly
# ---------------------------------------------------------------------------

def _voxel_index_map(
    iz: np.ndarray, iy: np.ndarray, ix: np.ndarray, *, grid_shape_zyx: tuple[int, int, int]
) -> np.ndarray:
    nz, ny, nx = grid_shape_zyx
    idx = np.full((nz, ny, nx), -1, dtype=np.int64)
    idx[iz, iy, ix] = np.arange(len(iz), dtype=np.int64)
    return idx


def _neighbors6(i: int, j: int, k: int) -> list[tuple[int, int, int]]:
    return [
        (i - 1, j, k),
        (i + 1, j, k),
        (i, j - 1, k),
        (i, j + 1, k),
        (i, j, k - 1),
        (i, j, k + 1),
    ]


# ---------------------------------------------------------------------------
# GPyTorch GP models
# ---------------------------------------------------------------------------

class _ExactGPModel:
    """Lazy wrapper — only imports gpytorch when instantiated."""

    def __new__(cls, train_x: torch_t.Tensor, train_y: torch_t.Tensor, likelihood: object):  # type: ignore[misc]
        import gpytorch

        class _M(gpytorch.models.ExactGP):
            def __init__(self, tx, ty, lik):
                super().__init__(tx, ty, lik)
                self.mean_module = gpytorch.means.ConstantMean()
                self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

            def forward(self, x):
                return gpytorch.distributions.MultivariateNormal(
                    self.mean_module(x), self.covar_module(x)
                )

        return _M(train_x, train_y, likelihood)


class _SVGPModel:
    """Lazy wrapper — only imports gpytorch when instantiated."""

    def __new__(cls, inducing_points: torch_t.Tensor):  # type: ignore[misc]
        import gpytorch

        class _M(gpytorch.models.ApproximateGP):
            def __init__(self, ind_pts):
                var_dist = gpytorch.variational.CholeskyVariationalDistribution(
                    ind_pts.size(0)
                )
                var_strat = gpytorch.variational.VariationalStrategy(
                    self, ind_pts, var_dist, learn_inducing_locations=True
                )
                super().__init__(var_strat)
                self.mean_module = gpytorch.means.ConstantMean()
                self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

            def forward(self, x):
                return gpytorch.distributions.MultivariateNormal(
                    self.mean_module(x), self.covar_module(x)
                )

        return _M(inducing_points)


def _select_inducing_points(x: torch_t.Tensor, n_inducing: int) -> torch_t.Tensor:
    import torch

    n = x.shape[0]
    if n <= n_inducing:
        return x.detach().clone()
    idx = torch.linspace(0, n - 1, n_inducing, dtype=torch.long)
    return x[idx].detach().clone()


# ---------------------------------------------------------------------------
# Core GP gradient statistics
# ---------------------------------------------------------------------------

def _gp_grad_stats(
    coords: np.ndarray,
    y: np.ndarray,
    *,
    n_mc: int = 64,
    n_iter_exact: int = 150,
    n_iter_svgp: int = 300,
    lr: float = 0.01,
    svgp_threshold: int = 512,
) -> dict[str, np.ndarray]:
    """Fit a GP to ``y(coords)``, draw MC gradient samples, return statistics.

    Parameters
    ----------
    coords
        ``(n, 3)`` float32, pre-normalized to [0,1]^3.
    y
        ``(n,)`` target scores.

    Returns
    -------
    dict with keys:
    - ``grad_mean``: ``(n, 3)`` mean gradient [z, y, x]
    - ``mag_mean``: ``(n,)`` mean gradient magnitude
    - ``pval``: ``(n,)`` one-sided p-values (H₀: grad mag = 0)
    """
    import gpytorch
    import torch

    n = coords.shape[0]
    x = torch.tensor(coords, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)

    if n <= svgp_threshold:
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        model = _ExactGPModel(x, y_t, likelihood)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
        model.train()
        likelihood.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(n_iter_exact):
            optimizer.zero_grad()
            loss = -mll(model(x), y_t)
            loss.backward()
            optimizer.step()
    else:
        inducing_pts = _select_inducing_points(x, n_inducing=512)
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        model = _SVGPModel(inducing_pts)
        mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=n)
        model.train()
        likelihood.train()
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(likelihood.parameters()), lr=lr
        )
        for _ in range(n_iter_svgp):
            optimizer.zero_grad()
            loss = -mll(model(x), y_t)
            loss.backward()
            optimizer.step()

    model.eval()
    likelihood.eval()

    x_req = x.detach().requires_grad_(True)
    with gpytorch.settings.fast_pred_var():
        pred = likelihood(model(x_req))

    grad_accum = torch.zeros(n, 3)
    mag_samples: list[torch_t.Tensor] = []

    for _ in range(n_mc):
        sample = pred.rsample()
        g = torch.autograd.grad(sample.sum(), x_req, retain_graph=True)[0].detach()
        grad_accum = grad_accum + g
        mag_samples.append(g.norm(dim=-1))

    grad_mean = (grad_accum / n_mc).numpy()
    mag_stack = torch.stack(mag_samples, dim=0).numpy()  # (n_mc, n)

    mag_mean = mag_stack.mean(axis=0)
    mag_se = mag_stack.std(axis=0) / np.sqrt(n_mc)

    z = np.where(mag_se > 0, mag_mean / mag_se, 0.0)
    pval = norm.sf(z).astype(np.float32)

    return {
        "grad_mean": grad_mean.astype(np.float32),
        "mag_mean": mag_mean.astype(np.float32),
        "pval": pval,
    }


# ---------------------------------------------------------------------------
# Multi-channel pathway gradient vectors (shared by comp_grad + progeny_grad)
# ---------------------------------------------------------------------------

def _pathway_grad_vectors(
    ad: ad_t.AnnData,
    scores: np.ndarray,
    *,
    names: list[str],
    grad_key: str,
    n_mc: int = 64,
    n_iter_exact: int = 150,
    n_iter_svgp: int = 300,
    lr: float = 0.01,
    svgp_threshold: int = 512,
) -> None:
    """Fit one GP per channel, compute gradient vectors + statistics, apply joint BH FDR.

    Writes to ``ad.obsm``:
    - ``{grad_key}``       : ``(n, C)`` gradient magnitudes
    - ``{grad_key}_z/y/x`` : ``(n, C)`` gradient vector components
    - ``{grad_key}_pval``  : ``(n, C)`` one-sided p-values
    - ``{grad_key}_fdr``   : ``(n, C)`` BH FDR q-values (joint across all voxels × channels)

    Writes to ``ad.uns``:
    - ``{grad_key}_names`` : list[str] channel names
    """
    coords = np.stack(
        [ad.obs["iz"].to_numpy(dtype=np.float32),
         ad.obs["iy"].to_numpy(dtype=np.float32),
         ad.obs["ix"].to_numpy(dtype=np.float32)],
        axis=1,
    )
    coords_min = coords.min(axis=0)
    coords_max = coords.max(axis=0)
    coords_norm = (coords - coords_min) / (coords_max - coords_min + 1e-8)

    n_vox, n_ch = scores.shape
    all_gz = np.zeros((n_vox, n_ch), dtype=np.float32)
    all_gy = np.zeros((n_vox, n_ch), dtype=np.float32)
    all_gx = np.zeros((n_vox, n_ch), dtype=np.float32)
    all_mag = np.zeros((n_vox, n_ch), dtype=np.float32)
    all_pval = np.ones((n_vox, n_ch), dtype=np.float32)

    for c in range(n_ch):
        stats = _gp_grad_stats(
            coords_norm,
            scores[:, c].astype(np.float32),
            n_mc=n_mc,
            n_iter_exact=n_iter_exact,
            n_iter_svgp=n_iter_svgp,
            lr=lr,
            svgp_threshold=svgp_threshold,
        )
        all_gz[:, c] = stats["grad_mean"][:, 0]
        all_gy[:, c] = stats["grad_mean"][:, 1]
        all_gx[:, c] = stats["grad_mean"][:, 2]
        all_mag[:, c] = stats["mag_mean"]
        all_pval[:, c] = stats["pval"]

    _, flat_fdr = fdrcorrection(all_pval.ravel(), alpha=0.05, method="indep")
    all_fdr = flat_fdr.reshape(n_vox, n_ch).astype(np.float32)

    ad.obsm[grad_key] = all_mag
    ad.obsm[f"{grad_key}_z"] = all_gz
    ad.obsm[f"{grad_key}_y"] = all_gy
    ad.obsm[f"{grad_key}_x"] = all_gx
    ad.obsm[f"{grad_key}_pval"] = all_pval
    ad.obsm[f"{grad_key}_fdr"] = all_fdr
    ad.uns[f"{grad_key}_names"] = list(names)


def _write_grad_image(
    sdata: SpatialData,
    ad: ad_t.AnnData,
    *,
    grad_key: str,
    image_key: str,
    names: list[str],
) -> None:
    """Write multi-channel gradient magnitude image to ``sdata.images``."""
    u = chroma_section(sdata)
    gshp = u.get("grid_shape_zyx")
    if gshp is None:
        raise KeyError("Missing chroma grid_shape_zyx.")
    nz, ny, nx = int(gshp[0]), int(gshp[1]), int(gshp[2])
    iz = ad.obs["iz"].to_numpy(dtype=np.int64)
    iy = ad.obs["iy"].to_numpy(dtype=np.int64)
    ix = ad.obs["ix"].to_numpy(dtype=np.int64)
    mag = np.asarray(ad.obsm[grad_key], dtype=np.float32)
    n_ch = mag.shape[1]
    vol = np.zeros((n_ch, nz, ny, nx), dtype=np.float32)
    for c in range(n_ch):
        vol[c, iz, iy, ix] = mag[:, c]
    yx = (min(ny, 256), min(nx, 256))
    darr = from_array(vol, chunks=(1, 1, yx[0], yx[1]))
    sdata.images[image_key] = Image3DModel.parse(
        darr,
        dims=("c", "z", "y", "x"),
        c_coords=names,
        chunks={"c": 1, "z": 1, "y": yx[0], "x": yx[1]},
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def comp_grad(
    sdata: SpatialData,
    *,
    key_table: str = Ck.T_VOXELS,
    comp_key: str = "comp",
    comp_celltypes_key: str = "comp_celltypes",
    grad_key: str = "comp_grad",
    image_key: str = Ck.E_COMP_GRAD,
    write_image: bool = True,
    n_mc: int = 64,
    n_iter_exact: int = 150,
    n_iter_svgp: int = 300,
    lr: float = 0.01,
    svgp_threshold: int = 512,
) -> None:
    """Compute GP gradient vectors for cell-type composition per voxel.

    Fits one sparse GP per cell type to the spatial composition field, draws
    MC gradient samples via the reparameterization trick, and records:

    - gradient vector (z/y/x components) per voxel per cell type
    - gradient magnitude
    - one-sided p-values (H₀: gradient magnitude = 0)
    - BH FDR q-values (joint across all voxels × cell types)

    A sparse GP (SVGP with 512 inducing points) is used when ``n_voxels > svgp_threshold``;
    otherwise an exact GP is used.

    Writes to ``tables['voxels'].obsm``:
    ``comp_grad``, ``comp_grad_z``, ``comp_grad_y``, ``comp_grad_x``,
    ``comp_grad_pval``, ``comp_grad_fdr``

    Also writes ``uns['comp_grad_names']`` and (if ``write_image``)
    ``images['comp_grad']`` with channels = cell type names.
    """
    ad = sdata.tables[key_table]
    if comp_key not in ad.obsm:
        raise KeyError(f"Missing adata.obsm[{comp_key!r}] (run tl.composition first).")
    comp = np.asarray(ad.obsm[comp_key], dtype=np.float32)
    if comp.ndim != 2:
        raise ValueError("composition must be 2D (n_voxels, n_celltypes).")
    names = list(ad.uns.get(comp_celltypes_key, [f"ct{i}" for i in range(comp.shape[1])]))

    _pathway_grad_vectors(
        ad, comp, names=names, grad_key=grad_key,
        n_mc=n_mc, n_iter_exact=n_iter_exact, n_iter_svgp=n_iter_svgp,
        lr=lr, svgp_threshold=svgp_threshold,
    )

    if write_image:
        _write_grad_image(sdata, ad, grad_key=grad_key, image_key=image_key, names=names)


def progeny_grad(
    sdata: SpatialData,
    *,
    key_table: str = Ck.T_VOXELS,
    scores_key: str = "score_ulm_progeny",
    pathway_names_key: str = "progeny_pathway_names",
    grad_key: str = "progeny_grad",
    image_key: str = Ck.E_PROGENY_GRAD,
    write_image: bool = True,
    n_mc: int = 64,
    n_iter_exact: int = 150,
    n_iter_svgp: int = 300,
    lr: float = 0.01,
    svgp_threshold: int = 512,
) -> None:
    """Compute GP gradient vectors for PROGENy pathway activity per voxel.

    Fits one sparse GP per PROGENy pathway to the spatial activity score field.
    GP gradient vectors identify spatial directions of maximal change in pathway
    signalling, providing interpretable spatial gradient estimates with rigorous
    statistical uncertainty quantification.

    Writes to ``tables['voxels'].obsm``:
    ``progeny_grad``, ``progeny_grad_z``, ``progeny_grad_y``, ``progeny_grad_x``,
    ``progeny_grad_pval``, ``progeny_grad_fdr``

    Also writes ``uns['progeny_grad_names']`` and (if ``write_image``)
    ``images['progeny_grad']`` with channels = pathway names.
    """
    ad = sdata.tables[key_table]
    if scores_key not in ad.obsm:
        raise KeyError(
            f"Missing adata.obsm[{scores_key!r}] (run tl.progeny first)."
        )
    scores = np.asarray(ad.obsm[scores_key], dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError("scores must be 2D (n_voxels, n_pathways).")
    names = list(ad.uns.get(pathway_names_key, [f"pw{i}" for i in range(scores.shape[1])]))

    _pathway_grad_vectors(
        ad, scores, names=names, grad_key=grad_key,
        n_mc=n_mc, n_iter_exact=n_iter_exact, n_iter_svgp=n_iter_svgp,
        lr=lr, svgp_threshold=svgp_threshold,
    )

    if write_image:
        _write_grad_image(sdata, ad, grad_key=grad_key, image_key=image_key, names=names)
