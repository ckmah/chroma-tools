from __future__ import annotations

from typing import Any, Literal, Tuple, TypedDict

import numpy as np
import pandas as pd


def make_synthetic_starmap(
    n_molecules: int = 50_000,
    n_genes: int = 1000,
    n_cells: int = 200,
    volume: Tuple[int, int, int] = (40, 512, 512),
    seed: int = 42,
) -> pd.DataFrame:
    """Synthesize a STARmap-like long table of molecule positions in a 3D volume.

    Invents ``n_cells`` Gaussian-ish centers, assigns gene counts from Dirichlet draws,
    and samples molecule coordinates around each center. Coordinates are continuous
    indices in the same range as the ``volume`` (not necessarily microns) unless
    you rescale for :func:`chroma_tools.io.from_molecules_dataframe`.

    Parameters
    ----------
    n_molecules, n_genes, n_cells
        Scale of the table and how many "cells" to spread molecules across.
    volume
        ``(Z, Y, X)`` upper index bounds (with small margins) for where molecules live.
    seed
        ``numpy`` RNG seed.

    Returns
    -------
    pandas.DataFrame
        Columns ``gene, x, y, z`` (or empty with those columns if no rows).
    """
    rng = np.random.default_rng(seed)
    genes = [f"Gene{i:04d}" for i in range(n_genes)]
    n_z, n_y, n_x = volume
    cz = rng.uniform(2, n_z - 2, n_cells)
    cy = rng.uniform(8, n_y - 8, n_cells)
    cx = rng.uniform(8, n_x - 8, n_cells)
    per_cell = max(1, n_molecules // n_cells)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    gix: list[np.ndarray] = []

    for i in range(n_cells):
        rates = rng.dirichlet(np.ones(n_genes) * 0.1) * per_cell
        gene_counts = rng.poisson(rates)
        total = int(gene_counts.sum())
        if total == 0:
            continue
        gi = np.repeat(np.arange(n_genes, dtype=np.int32), gene_counts.astype(np.int32))
        mz = np.clip(rng.normal(cz[i], 0.3, total), 0.0, float(n_z) - 0.0001)
        my = np.clip(rng.normal(cy[i], 0.1, total), 0.0, float(n_y) - 0.0001)
        mx = np.clip(rng.normal(cx[i], 0.1, total), 0.0, float(n_x) - 0.0001)
        zs.append(mz.astype(np.float64))
        ys.append(my.astype(np.float64))
        xs.append(mx.astype(np.float64))
        gix.append(gi)

    if not xs:
        return pd.DataFrame(columns=["gene", "x", "y", "z"])

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    z = np.concatenate(zs)
    gi_all = np.concatenate(gix)
    gene_arr = np.asarray(genes, dtype=object)[gi_all]
    return pd.DataFrame({"gene": gene_arr, "x": x, "y": y, "z": z})


class _BenchPipelineKwargs(TypedDict, total=False):
    voxel_size: tuple[float, float, float]
    foreground_percentile: float
    pca_n_components: int
    neighbors_n: int
    cluster_base_min: int
    cluster_n_neighbors: int
    cluster_n_epochs: int
    umap_maxiter: int


class BenchmarkPreset(TypedDict):
    """Keyword args for ``make_synthetic_starmap`` plus pipeline tuning for benchmarks."""

    n_molecules: int
    n_genes: int
    n_cells: int
    volume: tuple[int, int, int]
    seed: int
    pipeline: _BenchPipelineKwargs


# Presets scale so "large" is typically a few minutes on a laptop (pipeline-bound).
BENCHMARK_PRESETS: dict[str, BenchmarkPreset] = {
    "tiny": {
        "n_molecules": 2_000,
        "n_genes": 20,
        "n_cells": 4,
        "volume": (6, 32, 32),
        "seed": 0,
        "pipeline": {
            "voxel_size": (0.2, 0.5, 0.5),
            "foreground_percentile": 5.0,
            "pca_n_components": 5,
            "neighbors_n": 3,
            "cluster_base_min": 5,
            "cluster_n_neighbors": 15,
            "cluster_n_epochs": 20,
            "umap_maxiter": 200,
        },
    },
    "small": {
        "n_molecules": 35_000,
        "n_genes": 45,
        "n_cells": 60,
        "volume": (14, 72, 72),
        "seed": 1,
        "pipeline": {
            "voxel_size": (0.8, 1.5, 1.5),
            "foreground_percentile": 8.0,
            "pca_n_components": 8,
            "neighbors_n": 8,
            "cluster_base_min": 12,
            "cluster_n_neighbors": 12,
            "cluster_n_epochs": 30,
            "umap_maxiter": 300,
        },
    },
    "medium": {
        "n_molecules": 140_000,
        "n_genes": 70,
        "n_cells": 140,
        "volume": (18, 112, 112),
        "seed": 2,
        "pipeline": {
            "voxel_size": (1.0, 2.0, 2.0),
            "foreground_percentile": 10.0,
            "pca_n_components": 10,
            "neighbors_n": 12,
            "cluster_base_min": 25,
            "cluster_n_neighbors": 15,
            "cluster_n_epochs": 40,
            "umap_maxiter": 400,
        },
    },
    "large": {
        "n_molecules": 420_000,
        "n_genes": 95,
        "n_cells": 380,
        "volume": (22, 144, 144),
        "seed": 3,
        "pipeline": {
            "voxel_size": (1.2, 2.5, 2.5),
            "foreground_percentile": 12.0,
            "pca_n_components": 12,
            "neighbors_n": 15,
            "cluster_base_min": 45,
            "cluster_n_neighbors": 15,
            "cluster_n_epochs": 50,
            "umap_maxiter": 500,
        },
    },
}


def get_benchmark_preset(name: Literal["tiny", "small", "medium", "large"]) -> BenchmarkPreset:
    """Return a built-in benchmark configuration by name (synthetic + pipeline params).

    See ``BENCHMARK_PRESETS`` for the ``"tiny"`` through ``"large"`` key definitions.

    Parameters
    ----------
    name
        One of the preset names.

    Returns
    -------
    dict
        A :class:`BenchmarkPreset` dict: synthetic kwargs plus a ``"pipeline"`` sub-dict.
    """
    return BENCHMARK_PRESETS[name]


def benchmark_synthetic_and_pipeline_kwargs(
    name: str,
) -> tuple[dict[str, Any], _BenchPipelineKwargs]:
    """Split a named benchmark preset for :func:`make_synthetic_starmap` and the chroma pipeline.

    Returns
    -------
    synthetic_kwargs, pipeline_kwargs
        The first is ``n_molecules, n_genes, n_cells, volume, seed``; the second holds
        typical keys such as ``voxel_size`` and ``foreground_percentile`` for a benchmark runner.
    """
    p = BENCHMARK_PRESETS[name]
    syn = {k: p[k] for k in ("n_molecules", "n_genes", "n_cells", "volume", "seed")}
    return syn, p["pipeline"]
