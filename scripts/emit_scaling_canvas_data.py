#!/usr/bin/env python3
"""Emit TypeScript SCALING_RUNS and FITS blocks from benchmarks/scaling_results.json (for chroma canvas)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "benchmarks" / "scaling_results.json"


def _ols_loglog(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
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


def _sweep_x_label(row: dict) -> tuple[float, str]:
    sweep = row["sweep"]
    v = row["sweep_value"]
    if sweep == "n_foreground_voxels":
        x = float(v)
        return x, str(int(x)) if x == int(x) else str(x)
    if sweep == "voxel_size":
        assert isinstance(v, (list, tuple)) and len(v) == 3
        a, b, c = (float(t) for t in v)
        return (a + b + c) / 3.0, f"{int(a)},{int(b)},{int(c)}"
    if sweep == "volume":
        assert isinstance(v, (list, tuple)) and len(v) == 3
        a, b, c = (int(t) for t in v)
        p = a * b * c
        return float(p), f"{a},{b},{c}"
    if isinstance(v, (list, tuple)):
        return float(v[0]), str(v[0])
    return float(v), str(v)


def _ts_stages(st: dict) -> str:
    parts = [f"      {json.dumps(k)}: {v}" for k, v in sorted(st.items())]
    return "{\n" + ",\n".join(parts) + "\n    }"


def main() -> None:
    if not JSON_PATH.is_file():
        print(f"Missing {JSON_PATH}", file=sys.stderr)
        sys.exit(1)
    rows: list[dict] = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    rows = [r for r in rows if r.get("sweep") != "n_foreground_voxels"]
    rows = sorted(
        rows,
        key=lambda r: (r.get("sweep", ""), _sweep_x_label(r)[0]),
    )

    print("// --- SCALING_RUNS (paste over const SCALING_RUNS = [ ... ];) ---\n")
    print("const SCALING_RUNS: ScalingRunRow[] = [")
    for r in rows:
        x, x_label = _sweep_x_label(r)
        st = r.get("stages", {})
        print("  {")
        print(f'    sweep: {json.dumps(r["sweep"])},')
        print(f"    x: {repr(x)},")
        print(f'    xLabel: {json.dumps(x_label)},')
        print(f"    stages: {_ts_stages(st)},")
        print("  },")
    print("];")
    print()

    by_sweep: dict[str, list[dict]] = {}
    for r in rows:
        by_sweep.setdefault(r["sweep"], []).append(r)

    fits: dict[str, dict[str, dict[str, float]]] = {}
    for sweep, items in sorted(by_sweep.items()):
        fits[sweep] = {}
        stage_names: set[str] = set()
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
            slope, _intercept, r2 = _ols_loglog(np.array(xs), np.array(ys))
            nfit = len(xs)
            fits[sweep][stage] = {
                "slope": float(slope),
                "r2": float(r2) if r2 == r2 else float("nan"),
                "n": int(nfit),
            }

    def fmt_f(n: float) -> str:
        if n != n:
            return "Number.NaN"
        return repr(n)

    print("// --- FITS (paste over const FITS = { ... };) ---\n")
    print("const FITS: Record<")
    print("  string,")
    print("  Record<string, { slope: number; r2: number; n: number }>")
    print("> = {")
    for s in sorted(fits):
        print(f"  {json.dumps(s)}: {{")
        for st in sorted(fits[s].keys()):
            f = fits[s][st]
            print(
                f"    {json.dumps(st)}: "
                f"{{ slope: {fmt_f(f['slope'])}, r2: {fmt_f(f['r2'])}, n: {f['n']} }},"
            )
        print("  },")
    print("};")


if __name__ == "__main__":
    main()
