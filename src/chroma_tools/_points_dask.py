"""
Helpers for dask point tables: dask-expr can miss transform writeback after PointsModel.parse.
"""
from __future__ import annotations

from spatialdata.models._utils import DEFAULT_COORDINATE_SYSTEM
from spatialdata.transformations._utils import _get_transformations, _set_transformations
from spatialdata.transformations.transformations import Identity


def ensure_points_transform(ddf: object) -> None:
    t = _get_transformations(ddf)  # type: ignore[arg-type]
    if t is not None and len(t) > 0:
        return
    _set_transformations(  # type: ignore[type-arg]
        ddf,  # type: ignore[arg-type]
        {DEFAULT_COORDINATE_SYSTEM: Identity()},  # type: ignore[dict-item]
    )
