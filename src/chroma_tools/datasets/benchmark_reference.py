"""
Reference parameters aligned with ``scripts/run_dataset.py`` and summary stats from
``data/cell_assigned_gene_v1.csv`` (see ``tests/fixtures/cell_assigned_gene_v1_summary.json``).

Scaling benchmarks use **synthetic** tables; SCALING_HELD_* are the fixed point when one axis
is swept in ``tests/test_scaling_benchmarks.py``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# --- Defaults (match run_dataset.py fine mode) ---
VOXEL_SIZE_UM: tuple[float, float, float] = (2.0, 5.0, 5.0)
FOREGROUND_PERCENTILE: float = 25.0
PCA_N_COMPONENTS: int = 30
NEIGHBORS_N: int = 15
UMAP_MAXITER: int = 200
FILTER_GENES_BLANK_REGEX: str | None = r"^Blank_"
RANDOM_STATE: int = 0

# Synthetic STARmap: cell count and index box (z, y, x) for ``make_synthetic_starmap`` volume=.
SYNTHETIC_N_CELLS: int = 320
# Default (z, y, x) index box for ``make_synthetic_starmap`` when not sweeping volume.
SCALING_HELD_VOLUME: tuple[int, int, int] = (28, 180, 180)

# Non-swept parameters when one axis is varied in test_scaling_benchmarks.
SCALING_HELD_N_MOLECULES: int = 100_000
SCALING_HELD_N_GENES: int = 100
SCALING_HELD_VOXEL_UM: tuple[float, float, float] = (10.0, 10.0, 10.0)

# If tests/fixtures JSON is missing (e.g. sdist without tests/).
_FALLBACK_SUMMARY: dict[str, Any] = {
    "n_rows": 1_476_465,
    "n_genes_unique": 242,
}


def _repo_root_from_here() -> Path | None:
    here = Path(__file__).resolve()
    for p in (here.parents[i] for i in range(2, 7)):
        if (p / "pyproject.toml").is_file() and (p / "tests" / "fixtures").is_dir():
            return p
    return None


def load_reference_summary() -> dict[str, Any]:
    """Load JSON summary stats for the real STARmap reference table (e.g. row and gene counts).

    Resolution order: the ``CHROMA_REFERENCE_SUMMARY_JSON`` path if set and a file, else
    ``<repo>/tests/fixtures/cell_assigned_gene_v1_summary.json`` when running from
    a checkout, else a small hard-coded fallback when tests are not shipped (sdist).

    Returns
    -------
    dict
        Keys at least include ``"n_rows"`` and ``"n_genes_unique"``; others may be present
        in the JSON fixture.
    """
    env = os.environ.get("CHROMA_REFERENCE_SUMMARY_JSON")
    if env:
        path = Path(env)
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    root = _repo_root_from_here()
    if root is not None:
        fixture = root / "tests" / "fixtures" / "cell_assigned_gene_v1_summary.json"
        if fixture.is_file():
            return json.loads(fixture.read_text(encoding="utf-8"))
    return dict(_FALLBACK_SUMMARY)
