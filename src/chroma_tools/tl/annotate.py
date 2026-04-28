from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from spatialdata import SpatialData

from chroma_tools import _constants as Ck
from chroma_tools import pp as ch_pp
from chroma_tools._copy import maybe_copy_sdata
from chroma_tools._progress import step_bar
from chroma_tools._sdata_attrs import chroma_section, merge_chroma
from chroma_tools.tl import signature as tl_sig
from chroma_tools.tl.cluster import cluster_embed
from chroma_tools.tl.embed import pca
from chroma_tools.tl.foreground import foreground
from chroma_tools.tl.patches import (
    patch_composition_from_obs,
    patch_mean_obsm,
    voxel_to_patch_indices,
)
from chroma_tools.tl.spatial_shift import (
    patch_adjacency_six,
    patch_shift_composition,
    patch_shift_pathway,
)

Organism = Literal["human", "mouse"]


def score_celltypes(
    sdata: SpatialData,
    *,
    organism: Organism,
    tissue_type: str,
    gsea_tmin: int = 5,
    random_state: int | None = 0,
    skip_network_msigdb: bool = False,
) -> SpatialData:
    """Load MSigDB C8/M8, run GSEA per EVoC layer, assign cell types to voxels.

    Writes ``obs['celltype_pred']`` and ``uns['evoc_layer_pick_report']`` on the
    voxel table; stores organism/tissue/layer metadata via :func:`merge_chroma`.
    """
    ad = sdata.tables[Ck.T_VOXELS]
    layers = ad.uns["evoc_cluster_layers"]

    if skip_network_msigdb:
        genes = list(ad.var_names[: max(20, gsea_tmin + 2)])
        net = pd.DataFrame({"source": ["DUMMY_TISSUE_SET"] * len(genes), "target": genes})
    else:
        net = tl_sig.load_msigdb_celltype_net(organism, tissue_type)

    gsea_result = tl_sig.gsea_layers(
        ad, layers, net, tmin=gsea_tmin, seed=random_state, verbose=False
    )
    best_i, report = tl_sig.best_evoc_layer_by_margin(gsea_result)
    scores = gsea_result[best_i]
    layer_labels = np.asarray(layers[best_i], dtype=np.int32)
    tl_sig.assign_voxel_celltypes(ad, layer_labels, scores, min_score=0.0)

    ad.uns["evoc_layer_pick_report"] = report
    merge_chroma(
        sdata,
        **{
            **chroma_section(sdata),
            "annotation_organism": organism,
            "annotation_tissue_type": tissue_type,
            "annotation_evoc_layer": int(best_i),
            "n_msigdb_celltype_sets_used": int(net["source"].nunique()),
        },
    )
    return sdata


def add_hallmarks(
    sdata: SpatialData,
    *,
    organism: Organism,
    gsea_tmin: int = 5,
    seed: int | None = 0,
) -> SpatialData:
    """Run hallmark GSEA and store scores in ``obsm['score_gsea_hallmark']``.

    Requires ``obs['celltype_pred']`` to already be set (run :func:`score_celltypes` first).
    """
    ad = sdata.tables[Ck.T_VOXELS]
    tl_sig.add_hallmark_gsea(ad, organism, tmin=gsea_tmin, seed=seed, verbose=False)
    return sdata


def patch_embed(
    sdata: SpatialData,
    *,
    patch_size_zyx: tuple[int, int, int] = (4, 4, 4),
    stride_zyx: tuple[int, int, int] = (4, 4, 4),
) -> SpatialData:
    """Compute patch cell-type composition, hallmark means, and spatial-shift matrices.

    Requires ``obs['celltype_pred']`` and ``obsm['score_gsea_hallmark']`` on the
    voxel table. Writes ``patch_composition``, ``patch_hallmark_mean``,
    ``patch_shift_celltype``, ``patch_shift_pathway`` into ``uns``.
    """
    ad = sdata.tables[Ck.T_VOXELS]
    gshp = chroma_section(sdata)["grid_shape_zyx"]
    gshp_i = (int(gshp[0]), int(gshp[1]), int(gshp[2]))

    patch_grid = voxel_to_patch_indices(gshp_i, patch_size_zyx, stride_zyx)
    iz = ad.obs["iz"].to_numpy(dtype=np.int64)
    iy = ad.obs["iy"].to_numpy(dtype=np.int64)
    ix = ad.obs["ix"].to_numpy(dtype=np.int64)

    comp, _cats = patch_composition_from_obs(patch_grid, iz, iy, ix, ad.obs["celltype_pred"])
    phm = patch_mean_obsm(patch_grid, iz, iy, ix, np.asarray(ad.obsm["score_gsea_hallmark"]))

    adj = patch_adjacency_six(patch_grid.patch_grid_shape_zyx)
    ad.uns["patch_composition"] = comp
    ad.uns["patch_hallmark_mean"] = phm
    ad.uns["patch_shift_celltype"] = patch_shift_composition(comp, adj)
    ad.uns["patch_shift_pathway"] = patch_shift_pathway(phm, adj)
    ad.uns["patch_grid_shape_zyx"] = list(patch_grid.patch_grid_shape_zyx)
    return sdata


def annotate(
    sdata: SpatialData,
    *,
    organism: Organism,
    tissue_type: str,
    voxel_size: tuple[float, float, float] = (2.0, 5.0, 5.0),
    run_voxelize: bool = True,
    foreground_percentile: float = 25.0,
    pca_n_components: int = 30,
    patch_size_zyx: tuple[int, int, int] = (4, 4, 4),
    stride_zyx: tuple[int, int, int] = (4, 4, 4),
    gsea_tmin: int = 5,
    random_state: int | None = 0,
    copy: bool = False,
    skip_network_msigdb: bool = False,
    verbose: bool = True,
) -> SpatialData:
    """Run the full annotation pipeline in one call.

    Convenience wrapper over the individual step functions:
    :func:`~chroma_tools.pp.voxelize`, :func:`foreground`, :func:`pca`,
    :func:`cluster_embed`, :func:`score_celltypes`, :func:`add_hallmarks`,
    :func:`patch_embed`.

    Parameters
    ----------
    skip_network_msigdb
        Use a tiny placeholder cell-type net (for fast tests / air-gapped runs).
    verbose
        Show a step-by-step progress bar (marimo-native with tqdm fallback).
    """
    # foreground, pca, cluster, gsea, assign, patch_embed
    n_steps = 6
    if run_voxelize:
        n_steps += 1
    if not skip_network_msigdb:
        n_steps += 2  # load MSigDB network + hallmark GSEA

    s = maybe_copy_sdata(sdata, copy=copy)

    with step_bar(total=n_steps, title="annotate", show=verbose) as bar:
        if run_voxelize:
            bar.step("Voxelize", f"voxel size {voxel_size}")
            s = ch_pp.voxelize(s, voxel_size=voxel_size)

        bar.step("Foreground", f"{foreground_percentile}th-percentile mask")
        s = foreground(s, percentile=foreground_percentile)

        bar.step("PCA", f"{pca_n_components} components, log1p + L2")
        s = pca(s, n_components=pca_n_components, log1p=True, l2_normalize=True)

        bar.step("EVoC clustering", "multi-resolution Leiden")
        s = cluster_embed(s, random_state=random_state)

        ad = s.tables[Ck.T_VOXELS]
        layers = ad.uns["evoc_cluster_layers"]

        if skip_network_msigdb:
            genes = list(ad.var_names[: max(20, gsea_tmin + 2)])
            net = pd.DataFrame({"source": ["DUMMY_TISSUE_SET"] * len(genes), "target": genes})
        else:
            bar.step("Load MSigDB network", f"{organism} · {tissue_type}")
            net = tl_sig.load_msigdb_celltype_net(organism, tissue_type)

        bar.step("Cell-type GSEA", f"t_min={gsea_tmin}, {net['source'].nunique()} gene sets")
        gsea_result = tl_sig.gsea_layers(
            ad, layers, net, tmin=gsea_tmin, seed=random_state, verbose=False
        )

        bar.step("Assign cell types", "best EVoC layer by NES margin")
        best_i, report = tl_sig.best_evoc_layer_by_margin(gsea_result)
        scores = gsea_result[best_i]
        layer_labels = np.asarray(layers[best_i], dtype=np.int32)
        tl_sig.assign_voxel_celltypes(ad, layer_labels, scores, min_score=0.0)

        if not skip_network_msigdb:
            bar.step("Hallmark GSEA", "MSigDB H collection")
            tl_sig.add_hallmark_gsea(
                ad, organism, tmin=gsea_tmin, seed=random_state, verbose=False
            )
        else:
            ad.obsm["score_gsea_hallmark"] = np.zeros((ad.n_obs, 1), dtype=np.float32)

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

        bar.step("Patches & spatial shifts", f"size {patch_size_zyx}, stride {stride_zyx}")
        patch_embed(s, patch_size_zyx=patch_size_zyx, stride_zyx=stride_zyx)

    return s
