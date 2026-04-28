from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from spatialdata import SpatialData

from chroma_tools import _constants as Ck


def _as_numpy(x: object) -> np.ndarray:
    d = getattr(x, "compute", None)
    x2 = d() if callable(d) else x
    v = getattr(x2, "values", None)
    return np.asarray(v() if callable(v) else x2)


def slice_(
    sdata: SpatialData,
    key: str = Ck.E_COUNTS,
    *,
    kind: str = "images",
    axis: str = "z",
    index: int = 0,
    channel: int | None = None,
    cmap: str = "viridis",
    title: str | None = None,
) -> Figure:
    """Axis-aligned slice view of a 3D element."""
    if kind not in {"images", "labels"}:
        raise ValueError("kind must be 'images' or 'labels'")
    if axis not in {"z", "y", "x"}:
        raise ValueError("axis must be one of 'z', 'y', 'x'")

    el = (sdata.images if kind == "images" else sdata.labels).get(key)
    if el is None:
        raise KeyError(f"{kind}[{key!r}] not found")

    arr = _as_numpy(el.data)
    if arr.ndim == 4:
        if channel is None:
            arr = arr.sum(axis=0)
        else:
            arr = arr[int(channel)]
    if arr.ndim != 3:
        raise ValueError(f"expected 3D (z,y,x) after channel selection; got {arr.shape}")

    axm = {"z": 0, "y": 1, "x": 2}[axis]
    n = int(arr.shape[axm])
    i = int(np.clip(index, 0, max(0, n - 1)))
    if axis == "z":
        img = arr[i, :, :]
    elif axis == "y":
        img = arr[:, i, :]
    else:
        img = arr[:, :, i]

    fig, a = plt.subplots(figsize=(6, 5))
    im = a.imshow(img, cmap=cmap, aspect="auto", origin="lower")
    a.set_title(title or f"{kind}.{key} · {axis}={i}")
    a.axis("off")
    fig.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout()
    return fig

