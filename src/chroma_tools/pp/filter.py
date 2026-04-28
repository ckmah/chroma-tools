from __future__ import annotations

from typing import Optional

import dask.dataframe as dd
from spatialdata import SpatialData
from spatialdata.models import PointsModel

from chroma_tools import _constants as Ck
from chroma_tools._copy import maybe_copy_sdata
from chroma_tools._points_dask import ensure_points_transform


def filter_genes(
    sdata: SpatialData,
    *,
    drop_regex: Optional[str] = None,
    copy: bool = False,
) -> SpatialData:
    """Drop transcript points whose ``gene`` matches a regex (e.g. control probes).

    Parameters
    ----------
    sdata
        ``SpatialData`` with ``points`` transcript table.
    drop_regex
        If ``None``, return unchanged. Otherwise ``pandas.Series.str.contains`` with
        ``regex=True`` is used to keep rows that do **not** match.
    copy
        If true, work on a copy of ``sdata``.

    Returns
    -------
    spatialdata.SpatialData
        Object with the filtered :class:`spatialdata.models.PointsModel` in place.
    """
    s = maybe_copy_sdata(sdata, copy=copy)
    ddf: dd.DataFrame = s.points[Ck.T_POINTS]  # type: ignore[assignment]
    if drop_regex is None:
        return s
    g = ddf["gene"].astype(str)
    ddf2 = ddf[~g.str.contains(drop_regex, regex=True)]
    parsed = PointsModel.parse(ddf2, feature_key="gene", sort=True)
    ensure_points_transform(parsed)
    s.points[Ck.T_POINTS] = parsed
    return s
