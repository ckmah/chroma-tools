from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from spatialdata import SpatialData

from chroma_tools import _constants as Ck
from chroma_tools import pp as ch_pp
from chroma_tools._progress import step_bar
from chroma_tools._sdata_attrs import chroma_section, merge_chroma
from chroma_tools.tl import signature as tl_sig
from chroma_tools.tl.cluster import evoc
from chroma_tools.tl.embed import pca
from chroma_tools.tl.foreground import foreground
from chroma_tools.tl.spatial_outputs import (
    sync_clusters_label_to_best_evoc_layer,
    write_cell_type_labels,
)

Organism = Literal["human", "mouse"]


def celltypes(
    sdata: SpatialData,
    *,
    organism: Organism,
    tissue_type: str,
    gsea_tmin: int = 5,
    random_state: int | None = 0,
    skip_network_msigdb: bool = False,
) -> None:
    """Load MSigDB C8/M8, run decoupler ULM per EVoC layer, assign cell types to voxels.

    Writes ``obs['celltype_pred']`` and ``uns['evoc_layer_pick_report']`` on the
    voxel table; stores organism/tissue/layer metadata via :func:`merge_chroma`.
    """
    ad = sdata.tables[Ck.T_VOXELS]
    layers = ad.uns["evoc_cluster_layers"]

    if skip_network_msigdb:
        # No network access: avoid decoupler; still create a valid categorical output.
        ad.obs["celltype_pred"] = pd.Categorical(["unknown"] * ad.n_obs, categories=["unknown"])
        sync_clusters_label_to_best_evoc_layer(sdata, 0)
        write_cell_type_labels(sdata)
        ad.uns["evoc_layer_pick_report"] = {"skip_network_msigdb": True}
        best_i = 0
        net_n = 0
    else:
        net = tl_sig.load_msigdb_celltype_net(organism, tissue_type)
        ulm_result = tl_sig.ulm_layers(ad, layers, net, tmin=gsea_tmin, verbose=False)
        best_i, report = tl_sig.best_evoc_layer_by_margin(ulm_result)
        scores = ulm_result[best_i]
        layer_labels = np.asarray(layers[best_i], dtype=np.int32)
        tl_sig.assign_voxel_celltypes(ad, layer_labels, scores, min_score=0.0)
        sync_clusters_label_to_best_evoc_layer(sdata, best_i)
        write_cell_type_labels(sdata)
        ad.uns["evoc_layer_pick_report"] = report
        net_n = int(net["source"].nunique())
    merge_chroma(
        sdata,
        **{
            **chroma_section(sdata),
            "annotation_organism": organism,
            "annotation_tissue_type": tissue_type,
            "annotation_evoc_layer": int(best_i),
            "n_msigdb_celltype_sets_used": net_n,
        },
    )
    return



def progeny(
    sdata: SpatialData,
    *,
    organism: Organism,
    gsea_tmin: int = 5,
    key_table: str = Ck.T_VOXELS,
) -> None:
    """Score voxels for PROGENy pathway activity via decoupler ULM.

    Fetches the PROGENy prior weight matrix and runs decoupler ULM directly on
    per-voxel expression data (no pseudo-bulk aggregation needed here, since
    voxels are already spatial aggregates).

    Writes to ``tables['voxels']``:
    - ``obsm['score_ulm_progeny']``: ``(n_voxels, 14)`` pathway activity scores
    - ``uns['progeny_pathway_names']``: list of pathway names (e.g. ``['EGFR', ...]``)

    Call ``tl.progeny_grad(sdata)`` afterward to compute spatial gradient vectors.
    """
    ad_obj = sdata.tables[key_table]
    tl_sig.add_progeny_ulm(ad_obj, organism=organism, tmin=gsea_tmin)


def annotate(
    sdata: SpatialData,
    *,
    organism: Organism,
    tissue_type: str,
    voxel_size: tuple[float, float, float] = (2.0, 5.0, 5.0),
    run_voxelize: bool = True,
    foreground_percentile: float = 25.0,
    pca_n_components: int = 30,
    gsea_tmin: int = 5,
    random_state: int | None = 0,
    skip_network_msigdb: bool = False,
    verbose: bool = True,
) -> None:
    """Run the full annotation pipeline in one call.

    Convenience wrapper over the individual step functions:
    :func:`~chroma_tools.pp.voxelize`, :func:`foreground`, :func:`pca`,
    :func:`evoc`, :func:`celltypes`.

    Parameters
    ----------
    skip_network_msigdb
        Use a tiny placeholder cell-type net (for fast tests / air-gapped runs).
        Only affects cell-type assignment.
    verbose
        Show a step-by-step progress bar (marimo-native with tqdm fallback).
    """
    # foreground, pca, cluster, ulm, assign
    n_steps = 5
    if run_voxelize:
        n_steps += 1
    if not skip_network_msigdb:
        n_steps += 1  # load MSigDB network

    s = sdata

    with step_bar(total=n_steps, title="annotate", show=verbose) as bar:
        if run_voxelize:
            bar.step("Voxelize", f"voxel size {voxel_size}")
            ch_pp.voxelize(s, voxel_size=voxel_size)

        bar.step("Foreground", f"{foreground_percentile}th-percentile mask")
        foreground(s, percentile=foreground_percentile)

        bar.step("PCA", f"{pca_n_components} components, log1p + L2")
        pca(s, n_components=pca_n_components, log1p=True, l2_normalize=True)

        bar.step("EVoC clustering", "multi-resolution Leiden")
        evoc(s, random_state=random_state)

        ad = s.tables[Ck.T_VOXELS]
        layers = ad.uns["evoc_cluster_layers"]

        if skip_network_msigdb:
            genes = list(ad.var_names[: max(20, gsea_tmin + 2)])
            net = pd.DataFrame({"source": ["DUMMY_TISSUE_SET"] * len(genes), "target": genes})
        else:
            bar.step("Load MSigDB network", f"{organism} · {tissue_type}")
            net = tl_sig.load_msigdb_celltype_net(organism, tissue_type)

        bar.step("Cell-type ULM", f"t_min={gsea_tmin}, {net['source'].nunique()} gene sets")
        ulm_result = tl_sig.ulm_layers(ad, layers, net, tmin=gsea_tmin, verbose=False)

        bar.step("Assign cell types", "best EVoC layer by score margin")
        best_i, report = tl_sig.best_evoc_layer_by_margin(ulm_result)
        scores = ulm_result[best_i]
        layer_labels = np.asarray(layers[best_i], dtype=np.int32)
        tl_sig.assign_voxel_celltypes(ad, layer_labels, scores, min_score=0.0)

        sync_clusters_label_to_best_evoc_layer(s, best_i)
        write_cell_type_labels(s)

        ad.uns["evoc_layer_pick_report"] = report
        merge_chroma(
            s,
            **{
                **chroma_section(s),
                "annotation_organism": organism,
                "annotation_tissue_type": tissue_type,
                "annotation_evoc_layer": int(best_i),
                "n_msigdb_celltype_sets_used": int(net["source"].nunique()),
            },
        )

    return
