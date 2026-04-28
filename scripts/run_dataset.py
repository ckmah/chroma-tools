#!/usr/bin/env python3
from __future__ import annotations

import os
import time
from pathlib import Path

# DASK_DATAFRAME__QUERY_PLANNING=false triggers a removed-legacy import error; default expr is required.
if os.environ.get("DASK_DATAFRAME__QUERY_PLANNING", "").lower() in ("0", "false", "no"):
    os.environ.pop("DASK_DATAFRAME__QUERY_PLANNING", None)
# Dask DataFrame .attrs for PointsModel (dask-expr)
import chroma_tools._dask_spatialdata_compat  # noqa: F401
import chroma_tools as ch
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from spatialdata import SpatialData
from chroma_tools import _constants as Ck

matplotlib.use("agg")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
CSV = ROOT / "data" / "cell_assigned_gene_v1.csv"
ZOUT = OUT / "starmap_sample.zarr"
FIG = OUT / "diagnostics.png"
# Set CHROMA_COARSE=1 for coarser voxels and stricter foreground (faster embed on big tissue).
_COARSE = os.environ.get("CHROMA_COARSE", "").lower() in ("1", "true", "yes")


def _z_mid(s: SpatialData) -> int:
    k = s.images.get(Ck.E_COUNTS) or s.images.get(Ck.E_KDE)
    if k is None:
        return 0
    return int(k.data.shape[1] // 2)  # z is dim 1 in c z y x


def diagnostics(s: SpatialData) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    # panel 0: total counts, max along z
    d = s.images[Ck.E_COUNTS].data
    tot = d.sum(axis=0).compute()
    p0 = tot.max(axis=0)
    ax = axes[0, 0]
    im0 = ax.imshow(p0, cmap="magma", aspect="auto")
    ax.set_title("total counts, max over z")
    fig.colorbar(im0, ax=ax, fraction=0.046)

    # panel 1: clusters max over z
    cld = s.labels[Ck.E_CLUSTERS].data.compute()
    p1 = cld.max(axis=0) if cld.ndim == 3 else cld
    ax = axes[0, 1]
    im1 = ax.imshow(p1, cmap="tab20", aspect="auto")
    ax.set_title("EVoC, max over z")
    fig.colorbar(im1, ax=ax, fraction=0.046)

    # panel 2: foreground mask (max over z)
    fg = s.labels[Ck.E_FOREGROUND].data.compute()
    p2 = fg.max(axis=0) if fg.ndim == 3 else fg
    ax2 = axes[1, 0]
    im2 = ax2.imshow(p2, cmap="gray", aspect="auto")
    ax2.set_title("foreground mask, max over z")
    fig.colorbar(im2, ax=ax2, fraction=0.046)

    # mid-z slice, sum over genes
    arr = s.images[Ck.E_COUNTS]
    d3 = arr.data.sum(axis=0).compute()  # z, y, x
    z = _z_mid(s)
    z = min(z, d3.shape[0] - 1)
    ax3 = axes[1, 1]
    im3 = ax3.imshow(d3[z, :, :], cmap="viridis", aspect="auto")
    ax3.set_title(f"counts sum, z={z}")
    fig.colorbar(im3, ax=ax3, fraction=0.046)
    fig.tight_layout()
    canvas = FigureCanvasAgg(fig)
    canvas.print_figure(FIG, dpi=120)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    t = time.perf_counter()
    s = ch.io.read_starmap(
        CSV,
        coord_cols={"x": "X_um", "y": "Y_um", "z": "Z_um"},
        feature_col="Gene",
    )
    print("read_starmap", f"{time.perf_counter() - t:0.1f}s", flush=True)
    t = time.perf_counter()
    s = ch.pp.filter_genes(s, drop_regex=r"^Blank_")
    print("filter_genes", f"{time.perf_counter() - t:0.1f}s", flush=True)
    t = time.perf_counter()
    vs = (4.0, 10.0, 10.0) if _COARSE else (2.0, 5.0, 5.0)
    fg_pct = 40.0 if _COARSE else 25.0
    s = ch.pp.voxelize(s, voxel_size=vs, chunk=(1, 8, 128, 128))
    print("voxelize", f"{time.perf_counter() - t:0.1f}s", vs, flush=True)
    t = time.perf_counter()
    s = ch.tl.foreground(s, percentile=fg_pct)
    n_fg = s.tables[Ck.T_VOXELS].n_obs
    print("foreground", f"{time.perf_counter() - t:0.1f}s n_voxels={n_fg}", flush=True)
    t = time.perf_counter()
    s = ch.tl.pca(s, n_components=30, log1p=True, l2_normalize=True)
    print("pca", f"{time.perf_counter() - t:0.1f}s", flush=True)
    t = time.perf_counter()
    s = ch.tl.cluster_embed(s, random_state=0)
    evoc = s.tables[Ck.T_VOXELS].obs["evoc"].to_numpy()
    n_clusters = int(len(set(int(x) for x in evoc if int(x) >= 0)))
    n_noise = int(sum(int(x) < 0 for x in evoc))
    print(
        "cluster_embed",
        f"{time.perf_counter() - t:0.1f}s",
        f"n_clusters={n_clusters}",
        f"n_noise={n_noise}",
        flush=True,
    )
    t = time.perf_counter()
    diagnostics(s)
    print("diagnostics_png", f"{time.perf_counter() - t:0.1f}s -> {FIG}", flush=True)
    t = time.perf_counter()
    ch.io.write_zarr(
        s,
        ZOUT,
        overwrite=True,
        save_rasters=False,
    )
    wmsg = f"{time.perf_counter() - t:0.1f}s -> {ZOUT} (no raster sidecar, large volume)"
    print("write_zarr", wmsg, flush=True)
    print(
        "total",
        f"{time.perf_counter() - t_all:0.1f}s",
        "foreground_voxels=",
        n_fg,
        "n_evoc_clusters=",
        int(n_clusters),
        "n_evoc_noise=",
        int(n_noise),
        "chroma_tools=",
        ch.__version__,
        flush=True,
    )


if __name__ == "__main__":
    main()
