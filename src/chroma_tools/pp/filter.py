from __future__ import annotations

from typing import Optional

import dask.dataframe as dd
from spatialdata import SpatialData
from spatialdata.models import PointsModel

from chroma_tools import _constants as Ck
from chroma_tools._points_dask import ensure_points_transform


def filter_genes(
    sdata: SpatialData,
    *,
    drop_regex: Optional[str] = None,
    key_points: str = Ck.T_POINTS,
) -> None:
    """Drop transcript points whose ``gene`` matches a regex (e.g. control probes).

    Parameters
    ----------
    sdata
        ``SpatialData`` with ``points`` transcript table.
    drop_regex
        If ``None``, return unchanged. Otherwise ``pandas.Series.str.contains`` with
        ``regex=True`` is used to keep rows that do **not** match.
    key_points
        Which ``points[...]`` key to filter (default ``\"transcripts\"``).
    """
    ddf: dd.DataFrame = sdata.points[key_points]  # type: ignore[assignment]
    if drop_regex is None:
        return
    g = ddf["gene"].astype(str)
    ddf2 = ddf[~g.str.contains(drop_regex, regex=True)]
    parsed = PointsModel.parse(ddf2, feature_key="gene", sort=True)
    ensure_points_transform(parsed)
    sdata.points[key_points] = parsed
