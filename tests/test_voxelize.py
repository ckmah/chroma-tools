from __future__ import annotations

import numpy as np
import pandas as pd

import chroma_tools as ch
from chroma_tools import _constants as Ck


def test_voxelize_sum_matches_molecules():
    df = pd.DataFrame(
        {
            "x": [0.0, 0.4, 5.0, 5.0, -2.0],
            "y": [0.0, 0.0, 1.0, 1.0, 0.0],
            "z": [0.0, 0.0, 0.0, 0.0, 0.0],
            "gene": ["A", "A", "B", "B", "A"],
        }
    )
    s0 = ch.io.from_molecules_dataframe(df)
    s0 = ch.pp.voxelize(s0, voxel_size=(1.0, 1.0, 1.0))
    vol = s0.images[Ck.E_COUNTS].data.compute()
    assert vol.shape[0] == 2
    assert int(vol.sum()) == 5
    a_idx = list(s0.images[Ck.E_COUNTS].coords["c"].values).index("A")
    b_idx = list(s0.images[Ck.E_COUNTS].coords["c"].values).index("B")
    assert int(vol[a_idx].sum()) == 3
    assert int(vol[b_idx].sum()) == 2
