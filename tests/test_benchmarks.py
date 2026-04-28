"""
Performance benchmarks on the vectorized synthetic STARmap table.

Fast presets (``tiny``, ``small``) run by default. For medium/large (~minutes each):

  uv run pytest tests/test_benchmarks.py -m slow --benchmark-only

Or with timing table:

  uv run pytest tests/test_benchmarks.py -m slow --benchmark-only -v
"""

from __future__ import annotations

import pytest

import chroma_tools as ch
from chroma_tools import _constants as Ck
from chroma_tools.datasets.synthetic import (
    benchmark_synthetic_and_pipeline_kwargs,
    make_synthetic_starmap,
)


def _run_pipeline_preset(preset: str) -> None:
    syn_kw, pipe = benchmark_synthetic_and_pipeline_kwargs(preset)
    df = make_synthetic_starmap(**syn_kw)
    s = ch.io.from_molecules_dataframe(df, feature_key="gene")
    s = ch.pp.voxelize(s, voxel_size=pipe["voxel_size"])
    s = ch.tl.foreground(s, percentile=pipe["foreground_percentile"])
    s = ch.tl.pca(
        s, n_components=pipe["pca_n_components"], log1p=True, l2_normalize=True
    )
    s = ch.tl.cluster_embed(
        s,
        base_min_cluster_size=pipe["cluster_base_min"],
        n_neighbors=pipe["cluster_n_neighbors"],
        n_epochs=pipe["cluster_n_epochs"],
        random_state=0,
    )
    assert Ck.T_VOXELS in s.tables
    assert Ck.E_CLUSTERS in s.labels


@pytest.mark.parametrize("preset", ["tiny", "small"])
def test_benchmark_end_to_end_pipeline(benchmark, preset: str) -> None:
    benchmark.pedantic(
        lambda: _run_pipeline_preset(preset),
        rounds=1,
        iterations=1,
    )


@pytest.mark.slow
@pytest.mark.parametrize("preset", ["medium", "large"])
def test_benchmark_end_to_end_pipeline_slow(benchmark, preset: str) -> None:
    benchmark.pedantic(
        lambda: _run_pipeline_preset(preset),
        rounds=1,
        iterations=1,
    )


@pytest.mark.parametrize("preset", ["tiny", "small", "medium", "large"])
def test_benchmark_synthetic_build(benchmark, preset: str) -> None:
    syn_kw, _ = benchmark_synthetic_and_pipeline_kwargs(preset)

    def _build() -> None:
        make_synthetic_starmap(**syn_kw)

    benchmark.pedantic(_build, rounds=1, iterations=1)
