"""EVoC hierarchy visualization helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from wigglystuff import Treemap

from chroma_tools import _constants as Ck
from chroma_tools._sdata_attrs import chroma_section
from chroma_tools.tl.spatial_outputs import evoc_layer_labels_key


def _n_clusters(labels: np.ndarray) -> int:
    u = np.unique(labels)
    return int(np.sum(u >= 0))


def _infer_max_depth_from_width(n_per_layer: list[int], *, max_width: int) -> int:
    """Infer the maximum visible depth of the treemap based on
    the number of clusters per layer given a ``max_width``.
    """
    if max_width <= 0:
        raise ValueError("max_width must be positive")
    k = len(n_per_layer) - 1
    chosen = k
    for L in range(k, -1, -1):
        if n_per_layer[L] > max_width:
            chosen = L
            break
    return k - chosen


def _parent_map_mode(child: np.ndarray, parent: np.ndarray) -> dict[int, int]:
    out: dict[int, int] = {}
    child = np.asarray(child, dtype=np.int32)
    parent = np.asarray(parent, dtype=np.int32)
    for c in (int(x) for x in np.unique(child) if x >= 0):
        m = child == c
        p = parent[m]
        p = p[p >= 0]
        if p.size == 0:
            continue
        vals, counts = np.unique(p, return_counts=True)
        out[c] = int(vals[int(np.argmax(counts))])
    return out


def evoc(
    data: Any,
    *,
    key_table: str = Ck.T_VOXELS,
    max_width: int = 20,
    height: int = 420,
    width: int | str = "100%",
) -> Treemap:
    """Interactive treemap view of the EVoC layer hierarchy."""
    if hasattr(data, "tables") and hasattr(data, "labels"):
        ad = data.tables[key_table]
        layers = [np.asarray(x) for x in ad.uns["evoc_cluster_layers"]]
    else:
        layers = [np.asarray(x) for x in data]

    if not layers:
        raise ValueError("evoc_cluster_layers must be non-empty")

    n_per_layer = [_n_clusters(x) for x in layers]
    max_depth = _infer_max_depth_from_width(n_per_layer, max_width=max_width)

    k = len(layers) - 1
    parent_of: list[dict[int, int]] = []
    for L in range(0, k):
        parent_of.append(_parent_map_mode(layers[L], layers[L + 1]))

    leaf_values: dict[str, int] = {}
    for c0 in (int(x) for x in np.unique(layers[0]) if x >= 0):
        parts = [f"L0/{c0}"]
        cur = c0
        for L in range(0, k):
            pm = parent_of[L]
            if cur not in pm:
                break
            cur = pm[cur]
            parts.append(f"L{L + 1}/{cur}")
        path = "/".join(reversed(parts))
        leaf_values[path] = 1

    return Treemap.from_paths(
        leaf_values,
        root_name="EVoC",
        width=width,
        height=height,
        max_depth=max_depth,
    )


def evoc_layer_maxproj(
    sdata: Any,
    layer: int,
    *,
    key_table: str = Ck.T_VOXELS,
    axis: str = "z",
    unit: str = "um",
) -> Figure:
    """2D max-projection of a chosen ``evoc_cluster_layers[layer]`` on the 3D grid."""
    if layer < 0:
        raise ValueError("layer must be non-negative")
    ad = sdata.tables[key_table]
    layers = ad.uns["evoc_cluster_layers"]
    if layer >= len(layers):
        raise ValueError(f"layer {layer} not in 0..{len(layers) - 1}")

    lk = evoc_layer_labels_key(layer)
    if lk not in sdata.labels:
        raise KeyError(
            f"Missing labels[{lk!r}] (pre-rasterized EVoC layer). Run tl.evoc / annotate."
        )
    vol = np.asarray(getattr(sdata.labels[lk], "data", sdata.labels[lk]))
    if hasattr(vol, "compute"):
        vol = vol.compute()
    if hasattr(vol, "values"):
        vol = vol.values
    vol = np.asarray(vol).astype(np.int32, copy=False)
    nz, ny, nx = (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))

    axm = {"z": 0, "y": 1, "x": 2}[axis]
    p2d = vol.max(axis=axm) if vol.ndim == 3 else vol
    p2d_masked = np.ma.masked_equal(p2d, 0)
    vmax = int(p2d.max()) if p2d.size else 0
    vmax = max(1, vmax)

    extent = None
    u = chroma_section(sdata)
    if "voxel_size_zyx_um" in u and "index_origin_zyx" in u and unit == "um":
        vz, vy, vx = u["voxel_size_zyx_um"]  # type: ignore[misc]
        oz, oy, ox = u["index_origin_zyx"]  # type: ignore[misc]
        z0, z1 = float(oz) * float(vz), float(oz + nz) * float(vz)
        y0, y1 = float(oy) * float(vy), float(oy + ny) * float(vy)
        x0, x1 = float(ox) * float(vx), float(ox + nx) * float(vx)
        if axis == "z":
            extent = (x0, x1, y0, y1)
        elif axis == "y":
            extent = (x0, x1, z0, z1)
        else:
            extent = (y0, y1, z0, z1)

    ids = np.unique(vol)
    ids = ids[ids > 0]
    n_clu = int(ids.size)
    fig, a = plt.subplots(figsize=(6, 5))
    cmap = plt.get_cmap("tab20").copy()
    cmap.set_bad(color="black", alpha=0.0)
    im = a.imshow(
        p2d_masked,
        cmap=cmap,
        aspect="auto",
        vmin=1,
        vmax=vmax,
        origin="lower",
        extent=extent,
    )
    a.set_title(f"EVoC layer {layer} (max {axis} projection)  n={n_clu} clusters")
    if extent is not None:
        if axis == "z":
            a.set_xlabel(f"x ({unit})")
            a.set_ylabel(f"y ({unit})")
        elif axis == "y":
            a.set_xlabel(f"x ({unit})")
            a.set_ylabel(f"z ({unit})")
        else:
            a.set_xlabel(f"y ({unit})")
            a.set_ylabel(f"z ({unit})")
    fig.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout()
    return fig

