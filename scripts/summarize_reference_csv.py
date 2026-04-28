#!/usr/bin/env python3
"""One-pass summary of data/cell_assigned_gene_v1.csv for benchmark anchoring (dev utility)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "cell_assigned_gene_v1.csv"
OUT = ROOT / "tests" / "fixtures" / "cell_assigned_gene_v1_summary.json"


def main() -> None:
    df = pd.read_csv(
        CSV,
        usecols=["Gene", "X_um", "Y_um", "Z_um"],
    )
    summary = {
        "csv_path": str(CSV.relative_to(ROOT)),
        "n_rows": int(len(df)),
        "n_genes_unique": int(df["Gene"].nunique()),
        "X_um": {
            "min": float(df["X_um"].min()),
            "max": float(df["X_um"].max()),
        },
        "Y_um": {
            "min": float(df["Y_um"].min()),
            "max": float(df["Y_um"].max()),
        },
        "Z_um": {
            "min": float(df["Z_um"].min()),
            "max": float(df["Z_um"].max()),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
