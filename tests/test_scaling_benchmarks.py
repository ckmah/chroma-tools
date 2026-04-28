"""
1D scaling sweeps on synthetic molecules: manual per-axis lists; non-swept parameters at
``benchmark_reference.SCALING_HELD_*`` and ``SCALING_HELD_VOLUME``. The n_foreground_voxels
row is a single full-pipeline run at foreground percentile 0 (achieved count is the sweep x).

JSON: ``sweep_value``, ``sweep_value_log10``; for ``voxel_size`` the log x uses mean edge (µm);
for ``volume`` the log x uses the product of the z,y,x index box (synthetic grid cells).

Run:

  uv run pytest tests/test_scaling_benchmarks.py -m scaling -o addopts= --benchmark-disable -v

Write ``benchmarks/scaling_results.json``:

  CHROMA_WRITE_SCALING_JSON=1 uv run pytest tests/test_scaling_benchmarks.py -m scaling -o addopts=
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from chroma_tools.datasets import benchmark_reference as bref
from chroma_tools.datasets.benchmark_reference import load_reference_summary
from tests.benchmarks.scaling_harness import build_molecule_table, run_stages_from_df
from tests.benchmarks.scaling_store import SCALING_RESULTS

# Manual grids (see SCALING_HELD_* / SCALING_HELD_VOLUME for fixed inputs).
N_MOLECULES_VALS = (100_000, 500_000, 1_000_000, 5_000_000)
N_GENES_VALS = (100, 500, 1_000, 2_000)
VOXEL_UM_VALS: tuple[tuple[float, float, float], ...] = (
    (5.0, 5.0, 5.0),
    (10.0, 10.0, 10.0),
    (20.0, 20.0, 20.0),
)
# (z, y, x) index box: small to large; includes SCALING_HELD_VOLUME.
VOLUME_VALS: tuple[tuple[int, int, int], ...] = (
    (100, 50, 50),
    (100, 100, 100),
    (100, 1000, 1000),
    (100, 5000, 5000),
)
FOREGROUND_PERCENTILE_MAX_VOXELS = 0.0


def _sweep_scalar_for_log(sweep: str, value: object) -> float:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        a, b, c = (float(x) for x in value)
        if sweep == "volume":
            return float(int(a) * int(b) * int(c))
        return (a + b + c) / 3.0
    return float(value)


def _held_constant(sweep: str) -> dict[str, Any]:
    h: dict[str, Any] = {
        "n_molecules": bref.SCALING_HELD_N_MOLECULES,
        "n_genes": bref.SCALING_HELD_N_GENES,
        "voxel_size_um": list(bref.SCALING_HELD_VOXEL_UM),
    }
    if sweep != "volume":
        h["synthetic_volume_zyx"] = list(bref.SCALING_HELD_VOLUME)
    return h


def _record(sweep: str, value: object, result: dict, **extra: object) -> None:
    summary = load_reference_summary()
    slim_ref = {
        "n_rows": summary.get("n_rows"),
        "n_genes_unique": summary.get("n_genes_unique"),
    }
    row: dict[str, Any] = {
        "sweep": sweep,
        "sweep_value": list(value) if isinstance(value, tuple) else value,
        "reference_summary": slim_ref,
        "held_constant": _held_constant(sweep),
        "defaults": {
            "voxel_size_um": list(bref.VOXEL_SIZE_UM),
            "foreground_percentile_default": bref.FOREGROUND_PERCENTILE,
            "pca_n_components": bref.PCA_N_COMPONENTS,
            "neighbors_n": bref.NEIGHBORS_N,
            "umap_maxiter": bref.UMAP_MAXITER,
        },
        **result,
        **extra,
    }
    try:
        v = _sweep_scalar_for_log(sweep, value)
        row["sweep_value_log10"] = math.log10(v) if v > 0 else None
    except (TypeError, ValueError):
        row["sweep_value_log10"] = None
    if sweep == "n_foreground_voxels":
        meta = row.get("meta")
        if isinstance(meta, dict):
            n_got = meta.get("n_foreground_voxels")
            if n_got is not None:
                try:
                    row["achieved_n_fg_log10"] = math.log10(float(n_got))
                except (TypeError, ValueError):
                    row["achieved_n_fg_log10"] = None
    SCALING_RESULTS.append(row)


def _json_safe_sweep_value(voxel_size_um: tuple[float, float, float]) -> list[float]:
    return [float(x) for x in voxel_size_um]


@pytest.mark.scaling
@pytest.mark.slow
@pytest.mark.parametrize("n_molecules", N_MOLECULES_VALS)
def test_scaling_sweep_n_molecules(n_molecules: int) -> None:
    df = build_molecule_table(
        n_molecules=n_molecules,
        n_genes=bref.SCALING_HELD_N_GENES,
        n_cells=bref.SYNTHETIC_N_CELLS,
        volume=bref.SCALING_HELD_VOLUME,
        seed=11,
    )
    out = run_stages_from_df(
        df, voxel_size=bref.SCALING_HELD_VOXEL_UM
    )
    _record(
        "n_molecules",
        n_molecules,
        out,
        n_genes_fixed=bref.SCALING_HELD_N_GENES,
    )


@pytest.mark.scaling
@pytest.mark.slow
@pytest.mark.parametrize("n_genes", N_GENES_VALS)
def test_scaling_sweep_n_genes(n_genes: int) -> None:
    df = build_molecule_table(
        n_molecules=bref.SCALING_HELD_N_MOLECULES,
        n_genes=n_genes,
        n_cells=bref.SYNTHETIC_N_CELLS,
        volume=bref.SCALING_HELD_VOLUME,
        seed=12,
    )
    out = run_stages_from_df(
        df, voxel_size=bref.SCALING_HELD_VOXEL_UM
    )
    _record(
        "n_genes",
        n_genes,
        out,
        n_molecules_fixed=bref.SCALING_HELD_N_MOLECULES,
    )


@pytest.mark.scaling
@pytest.mark.slow
@pytest.mark.parametrize(
    "voxel_size_um",
    VOXEL_UM_VALS,
    ids=["5-5-5-um", "10-10-10-um", "20-20-20-um"],
)
def test_scaling_sweep_voxel_size(voxel_size_um: tuple[float, float, float]) -> None:
    df = build_molecule_table(
        n_molecules=bref.SCALING_HELD_N_MOLECULES,
        n_genes=bref.SCALING_HELD_N_GENES,
        n_cells=bref.SYNTHETIC_N_CELLS,
        volume=bref.SCALING_HELD_VOLUME,
        seed=13,
    )
    out = run_stages_from_df(
        df, voxel_size=tuple(voxel_size_um)
    )
    _record(
        "voxel_size",
        _json_safe_sweep_value(voxel_size_um),
        out,
    )


@pytest.mark.scaling
@pytest.mark.slow
@pytest.mark.parametrize(
    "volume_zyx",
    VOLUME_VALS,
    ids=[f"vol-{a}-{b}-{c}" for a, b, c in VOLUME_VALS],
)
def test_scaling_sweep_volume(volume_zyx: tuple[int, int, int]) -> None:
    df = build_molecule_table(
        n_molecules=bref.SCALING_HELD_N_MOLECULES,
        n_genes=bref.SCALING_HELD_N_GENES,
        n_cells=bref.SYNTHETIC_N_CELLS,
        volume=volume_zyx,
        seed=15,
    )
    out = run_stages_from_df(
        df, voxel_size=bref.SCALING_HELD_VOXEL_UM
    )
    _record("volume", volume_zyx, out)


@pytest.mark.scaling
@pytest.mark.slow
def test_scaling_sweep_n_foreground_voxels_dependent() -> None:
    df = build_molecule_table(
        n_molecules=bref.SCALING_HELD_N_MOLECULES,
        n_genes=bref.SCALING_HELD_N_GENES,
        n_cells=bref.SYNTHETIC_N_CELLS,
        volume=bref.SCALING_HELD_VOLUME,
        seed=14,
    )
    out = run_stages_from_df(
        df,
        voxel_size=bref.SCALING_HELD_VOXEL_UM,
        foreground_percentile=FOREGROUND_PERCENTILE_MAX_VOXELS,
    )
    n_fg = int(out.get("meta", {}).get("n_foreground_voxels", 0))
    _record(
        "n_foreground_voxels",
        n_fg,
        out,
        dependent_variable="n_foreground_voxels",
        foreground_percentile_used=FOREGROUND_PERCENTILE_MAX_VOXELS,
    )
