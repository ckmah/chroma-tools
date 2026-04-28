from __future__ import annotations

from collections.abc import Sequence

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


def projection(
    sdata: SpatialData,
    key: str = Ck.E_COUNTS,
    *,
    kind: str = "images",
    axis: str = "z",
    channel: int | None = None,
    reducer: str = "max",
    cmap: str = "viridis",
    title: str | None = None,
) -> Figure:
    """2D projection of a 3D image/label element.

    This is a lightweight Matplotlib helper for quick inspection. It supports:

    - `images[key]` with data shaped like `(c, z, y, x)` or `(z, y, x)`
    - `labels[key]` with data shaped like `(z, y, x)`
    """
    if kind not in {"images", "labels"}:
        raise ValueError("kind must be 'images' or 'labels'")
    if axis not in {"z", "y", "x"}:
        raise ValueError("axis must be one of 'z', 'y', 'x'")
    if reducer not in {"max", "sum", "mean"}:
        raise ValueError("reducer must be one of 'max', 'sum', 'mean'")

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
    if reducer == "max":
        img = arr.max(axis=axm)
    elif reducer == "sum":
        img = arr.sum(axis=axm)
    else:
        img = arr.mean(axis=axm)

    fig, a = plt.subplots(figsize=(6, 5))
    im = a.imshow(img, cmap=cmap, aspect="auto", origin="lower")
    a.set_title(title or f"{kind}.{key} · {reducer} over {axis}")
    a.axis("off")
    fig.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout()
    return fig

