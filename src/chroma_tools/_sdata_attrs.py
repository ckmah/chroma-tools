"""Top-level metadata on ``SpatialData``; older API has no ``.attrs`` on the root object."""
from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any, TypeVar, cast

from spatialdata import SpatialData

from chroma_tools import _constants as Ck

S = TypeVar("S", bound=SpatialData)
_MISSING = object()


def mutable_sdata_bag(s: S) -> MutableMapping[str, Any]:
    a = getattr(s, "attrs", _MISSING)
    if a is not _MISSING and a is not None and isinstance(a, (dict, MutableMapping)):
        return cast(MutableMapping[str, Any], a)
    b = getattr(s, "_chroma_sdata_bag", None)
    if b is None or not isinstance(b, (dict, MutableMapping)):
        b = {}
        s._chroma_sdata_bag = b
    return cast(MutableMapping[str, Any], b)


def merge_chroma(s: S, **updates: Any) -> None:
    bag = mutable_sdata_bag(s)
    inner = bag.get(Ck.UNS_KEY)
    inner = inner if isinstance(inner, dict) else {}
    bag[Ck.UNS_KEY] = {**inner, **updates}


def chroma_section(s: S) -> dict[str, Any]:
    bag = mutable_sdata_bag(s)
    inner = bag.get(Ck.UNS_KEY)
    return dict(inner) if isinstance(inner, dict) else {}
