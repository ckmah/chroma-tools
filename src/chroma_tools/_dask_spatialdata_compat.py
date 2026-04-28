"""
spatialdata PointsModel uses DaskDataFrame.attrs; dask-expr collections omit it.
Initialize _attrs (the internal dict used by spatialdata's AttrsAccessor) in
FrameBase.__init__ before any PointsModel.parse() runs.

Note: we set self._attrs directly rather than self.attrs = {} to avoid shadowing
spatialdata's AttrsAccessor descriptor, which validates that .attrs is always an
accessor instance rather than a plain dict.
"""
from __future__ import annotations


def apply() -> None:
    from dask.dataframe.dask_expr._collection import FrameBase

    if getattr(FrameBase.__init__, "_chroma_spatialdata_patch", False):
        return
    _orig = FrameBase.__init__

    def _wrapped(self: object, expr: object) -> None:  # noqa: ANN001
        _orig(self, expr)  # type: ignore[misc]
        if not hasattr(self, "_attrs"):
            self._attrs = {}  # type: ignore[attr-defined]

    _wrapped._chroma_spatialdata_patch = True  # type: ignore[attr-defined]
    FrameBase.__init__ = _wrapped  # type: ignore[assignment]


apply()
