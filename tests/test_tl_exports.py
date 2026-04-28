from __future__ import annotations

import chroma_tools as ch


def test_kde_removed_from_public_tl():
    assert not hasattr(ch.tl, "kde")
