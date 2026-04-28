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


def clusters(
    sdata: SpatialData,
    *,
    key_labels: str = Ck.E_CLUSTERS,
    axis: str = "z",
    reducer: str = "max",
    cmap: str = "tab20",
    title: str | None = None,
) -> Figure:
    """Quick 2D projection view of a 3D cluster label volume."""
    if axis not in {"z", "y", "x"}:
        raise ValueError("axis must be one of 'z', 'y', 'x'")
    if reducer not in {"max", "sum"}:
        raise ValueError("reducer must be 'max' or 'sum'")
    if key_labels not in sdata.labels:
        raise KeyError(f"labels[{key_labels!r}] not found")

    arr = _as_numpy(sdata.labels[key_labels].data)
    if arr.ndim != 3:
        raise ValueError(f"expected 3D labels (z,y,x); got {arr.shape}")

    axm = {"z": 0, "y": 1, "x": 2}[axis]
    img = arr.max(axis=axm) if reducer == "max" else arr.sum(axis=axm)
    img = np.asarray(img)
    masked = np.ma.masked_equal(img, 0)

    fig, a = plt.subplots(figsize=(6, 5))
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(color="black", alpha=0.0)
    im = a.imshow(masked, cmap=cm, aspect="auto", origin="lower")
    a.set_title(title or f"labels.{key_labels} · {reducer} over {axis}")
    a.axis("off")
    fig.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout()
    return fig

