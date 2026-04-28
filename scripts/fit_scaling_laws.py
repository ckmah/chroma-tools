#!/usr/bin/env python3
"""
Fit log10(time) vs log10(sweep value) per stage from ``benchmarks/scaling_results.json``.

Usage:
  CHROMA_WRITE_SCALING_JSON=1 uv run pytest tests/test_scaling_benchmarks.py -m scaling -o addopts=
  uv run python scripts/fit_scaling_laws.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "benchmarks" / "scaling_results.json"


def _ols_loglog(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return slope, intercept, r2 in log-log space (base 10)."""
    mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return float("nan"), float("nan"), float("nan")
    lx = np.log10(x[mask])
    ly = np.log10(y[mask])
    coef = np.polyfit(lx, ly, 1)
    slope, intercept = float(coef[0]), float(coef[1])
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return slope, intercept, r2


def main() -> None:
    if not JSON_PATH.is_file():
        print(
            f"Missing {JSON_PATH}; run scaling pytest with CHROMA_WRITE_SCALING_JSON=1.",
            file=sys.stderr,
        )
        sys.exit(1)
    rows = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    by_sweep: dict[str, list[dict]] = {}
    for r in rows:
        by_sweep.setdefault(r["sweep"], []).append(r)

    fits: dict[str, dict[str, dict[str, float]]] = {}
    for sweep, items in sorted(by_sweep.items()):
        fits[sweep] = {}
        stage_names = set()
        for it in items:
            stage_names.update(it.get("stages", {}).keys())
        for stage in sorted(stage_names):
            xs, ys = [], []
            for it in items:
                st = it.get("stages", {})
                if stage not in st:
                    continue
                t = st[stage]
                if t <= 0:
                    continue
                sv = it.get("sweep_value")
                if sweep == "n_foreground_voxels":
                    x = it.get("meta", {}).get("n_foreground_voxels", sv)
                elif sweep == "voxel_size" and isinstance(sv, (list, tuple)) and len(sv) == 3:
                    x = sum(float(v) for v in sv) / 3.0
                elif sweep == "volume" and isinstance(sv, (list, tuple)) and len(sv) == 3:
                    x = float(int(sv[0]) * int(sv[1]) * int(sv[2]))
                else:
                    x = sv
                xs.append(float(x))
                ys.append(float(t))
            slope, intercept, r2 = _ols_loglog(np.array(xs), np.array(ys))
            fits[sweep][stage] = {"slope": slope, "intercept": intercept, "r2": r2, "n": len(xs)}

    out = {"fits": fits, "source": str(JSON_PATH.relative_to(ROOT))}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
