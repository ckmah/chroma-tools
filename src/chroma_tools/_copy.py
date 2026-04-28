from __future__ import annotations

from copy import deepcopy
from typing import TypeVar

from spatialdata import SpatialData

T = TypeVar("T", bound=SpatialData)


def maybe_copy_sdata(sdata: T, *, copy: bool) -> T:
    return deepcopy(sdata) if copy else sdata
