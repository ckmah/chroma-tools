from __future__ import annotations

import numpy as np
import pandas as pd

from chroma_tools.tl.signature import (
    best_evoc_layer_by_margin,
    cluster_mean_expression,
    filter_celltype_net_by_tissue,
    parse_celltype_set_name,
    tissue_matches_set,
)


def test_cluster_mean_expression_shape_and_ordering():
    rng = np.random.default_rng(0)
    n_obs, n_genes = 100, 20
    X = rng.normal(size=(n_obs, n_genes)).astype(np.float32)
    labels = rng.integers(0, 4, size=n_obs)
    var_names = [f"g{i}" for i in range(n_genes)]
    mean_df = cluster_mean_expression(X, labels, var_names)
    assert mean_df.shape == (4, n_genes)
    assert list(mean_df.columns) == var_names
    m0 = X[labels == 0].mean(axis=0)
    np.testing.assert_allclose(mean_df.loc[0].to_numpy(), m0, rtol=1e-5)


def test_best_layer_by_dominant_signature_margin():
    s0 = pd.DataFrame([[5.0, 1.0], [0.5, 4.0]], index=[0, 1], columns=["SET_A", "SET_B"])
    s1 = pd.DataFrame(
        [[3.0, 2.9, 2.8], [2.9, 3.0, 2.8], [2.8, 2.9, 3.0]],
        index=[0, 1, 2],
        columns=["SET_A", "SET_B", "SET_C"],
    )
    idx, report = best_evoc_layer_by_margin([s0, s1], tau=0.25)
    assert idx == 0
    assert report["layer_scores"][0] >= report["layer_scores"][1]


def test_filter_celltype_net_by_tissue():
    net = pd.DataFrame(
        {
            "source": ["AUTHOR_BLOOD_CD4_T", "AUTHOR_LIVER_HEP"],
            "target": ["CD4", "ALB"],
        }
    )
    sub = filter_celltype_net_by_tissue(net, "human", "blood")
    assert len(sub) == 1
    assert sub.iloc[0]["source"] == "AUTHOR_BLOOD_CD4_T"


def test_parse_and_match_tissue():
    assert parse_celltype_set_name("PREFIX_BLOOD_SUBTYPE", "human") == "blood"
    assert tissue_matches_set("FOO_LIVER_BAR", "human", "liver")
