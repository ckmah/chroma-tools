"""
Per-stage wall-clock timings for scaling sweeps (synthetic data, reference defaults).
"""
from __future__ import annotations

import time
from typing import Any

import pandas as pd
from spatialdata import SpatialData

import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets import benchmark_reference as bref


def _clock() -> float:
    return time.perf_counter()


def foreground_voxel_count(sdata: SpatialData) -> int:
    return int(sdata.tables[Ck.T_VOXELS].n_obs)


def search_percentile_for_n_fg(
    s_voxelized: SpatialData,
    target_n: int,
    *,
    rel_tol: float = 0.12,
    max_iter: int = 40,
) -> tuple[float, int]:
    """
    Find ``percentile`` for ``tl.foreground`` so voxel count is near ``target_n``.
    Higher percentile yields fewer foreground voxels (stricter threshold); ``n(percentile)``
    is monotone decreasing in percentile.

    ``s_voxelized`` must have ``images['counts']`` from ``pp.voxelize``.
    """

    def n_at(pct: float) -> int:
        s = ch.tl.foreground(s_voxelized, percentile=pct, copy=True)
        return foreground_voxel_count(s)

    lo_p, hi_p = 0.1, 99.9
    n_large = n_at(lo_p)
    n_small = n_at(hi_p)
    lo_n, hi_n = max(n_large, n_small), min(n_large, n_small)
    target_clamped = int(max(hi_n, min(lo_n, target_n)))

    lo, hi = float(lo_p), float(hi_p)
    best_p, best_n = 50.0, n_at(50.0)
    tol_n = max(3, int(rel_tol * max(target_clamped, 1)))
    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        n_mid = n_at(mid)
        best_p, best_n = mid, n_mid
        if abs(n_mid - target_clamped) <= tol_n:
            break
        if n_mid > target_clamped:
            lo = mid
        else:
            hi = mid

    return best_p, best_n


def build_molecule_table(
    *,
    n_molecules: int,
    n_genes: int,
    n_cells: int,
    volume: tuple[int, int, int],
    seed: int,
) -> pd.DataFrame:
    from chroma_tools.datasets.synthetic import make_synthetic_starmap

    return make_synthetic_starmap(
        n_molecules=n_molecules,
        n_genes=n_genes,
        n_cells=n_cells,
        volume=volume,
        seed=seed,
    )


def run_stages_from_df(
    df: pd.DataFrame,
    *,
    voxel_size: tuple[float, float, float],
    foreground_percentile: float | None = None,
    skip_after_voxelize: bool = False,
) -> dict[str, Any]:
    """
    Run pipeline from a molecule DataFrame; return stage name -> seconds and metadata.
    If ``skip_after_voxelize`` is True, stop after ``voxelize`` (for n_fg percentile search).
    """
    chref = bref
    fg_pct = (
        foreground_percentile
        if foreground_percentile is not None
        else chref.FOREGROUND_PERCENTILE
    )

    timings: dict[str, float] = {}
    meta: dict[str, Any] = {}

    t0 = _clock()
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    timings["io"] = _clock() - t0

    t0 = _clock()
    s = ch.pp.voxelize(s, voxel_size=voxel_size)
    timings["voxelize"] = _clock() - t0

    if skip_after_voxelize:
        meta["stopped_after"] = "voxelize"
        return {"stages": timings, "meta": meta}

    t0 = _clock()
    s = ch.tl.foreground(s, percentile=fg_pct)
    timings["foreground"] = _clock() - t0
    meta["n_foreground_voxels"] = foreground_voxel_count(s)

    t0 = _clock()
    s = ch.tl.pca(
        s,
        n_components=chref.PCA_N_COMPONENTS,
        log1p=True,
        l2_normalize=True,
    )
    timings["pca"] = _clock() - t0

    t0 = _clock()
    s = ch.tl.cluster_embed(s, random_state=chref.RANDOM_STATE)
    timings["cluster_embed"] = _clock() - t0

    assert Ck.T_VOXELS in s.tables
    assert Ck.E_CLUSTERS in s.labels

    return {"stages": dict(timings), "meta": meta}


def run_stages_n_fg_sweep(
    s_voxelized: SpatialData,
    target_n_fg: int,
    *,
    voxel_size: tuple[float, float, float],
) -> dict[str, Any]:
    """
    Binary-search foreground percentile, then time foreground + embedding stages.
    ``s_voxelized`` must already include ``images['counts']`` (and chroma metadata from voxelize).
    """
    chref = bref
    pct, n_got = search_percentile_for_n_fg(s_voxelized, target_n_fg)
    timings: dict[str, float] = {}

    t0 = _clock()
    s = ch.tl.foreground(s_voxelized, percentile=pct, copy=True)
    timings["foreground"] = _clock() - t0

    t0 = _clock()
    s = ch.tl.pca(
        s,
        n_components=chref.PCA_N_COMPONENTS,
        log1p=True,
        l2_normalize=True,
    )
    timings["pca"] = _clock() - t0

    t0 = _clock()
    s = ch.tl.cluster_embed(s, random_state=chref.RANDOM_STATE)
    timings["cluster_embed"] = _clock() - t0

    meta = {
        "foreground_percentile": pct,
        "n_foreground_voxels": n_got,
        "n_foreground_target": target_n_fg,
        "voxel_size": list(voxel_size),
    }
    return {"stages": timings, "meta": meta}


def voxelize_only_from_df(
    df: pd.DataFrame,
    *,
    voxel_size: tuple[float, float, float],
) -> SpatialData:
    """Build through ``voxelize`` (counts volume) for workflows that search foreground percentile."""
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    s = ch.pp.voxelize(s, voxel_size=voxel_size)
    return s
