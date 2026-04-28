from __future__ import annotations

import importlib.util
from typing import Any

from spatialdata import SpatialData


def view(sdata: SpatialData) -> Any:
    """Display images and label volumes in a napari window.

    All ``sdata.images`` are added as 3D image layers and ``sdata.labels`` as label
    layers. Requires the optional ``napari`` extra.
    """
    if importlib.util.find_spec("napari") is None:
        raise ImportError("napari is not installed. Use: uv sync --extra napari")
    import napari  # type: ignore[import-not-found]

    viewer = napari.Viewer()
    for k, el in sdata.images.items():
        arr = el.data
        d = arr.compute() if hasattr(arr, "compute") else arr
        d = d.values if hasattr(d, "values") else d
        viewer.add_image(d, name=f"image:{k}", colormap="viridis")
    for k, el in sdata.labels.items():
        arr = el.data
        d = arr.compute() if hasattr(arr, "compute") else arr
        d = d.values if hasattr(d, "values") else d
        viewer.add_labels(d, name=f"labels:{k}")
    return viewer

