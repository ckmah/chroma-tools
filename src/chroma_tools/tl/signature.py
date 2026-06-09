from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import anndata as ad
import decoupler as dc
import numpy as np
import pandas as pd
from scipy import sparse

if TYPE_CHECKING:
    from numpy.typing import NDArray

Organism = Literal["human", "mouse"]

_DATA_DIR = Path(__file__).parent / "_data"

_CELLTYPE_GMT: dict[str, str] = {
    "human": "c8.all.v2026.1.Hs.symbols.gmt",
    "mouse": "m8.all.v2026.1.Mm.symbols.gmt",
}

# Longer phrases first for substring matching in MSigDB C8/M8 set names.
_TISSUE_SUBSTRINGS: tuple[str, ...] = (
    "BONE_MARROW",
    "LYMPH_NODE",
    "LYMPHOID",
    "INTESTINE",
    "PANCREAS",
    "SPLEEN",
    "ADIPOSE",
    "MUSCLE",
    "KIDNEY",
    "LIVER",
    "LUNG",
    "BRAIN",
    "BLOOD",
    "HEART",
    "SKIN",
    "EYE",
    "OVARY",
    "TESTIS",
    "UTERUS",
    "BLADDER",
)


def parse_celltype_set_name(set_name: str, organism: Organism) -> str:
    """Derive a normalized tissue tag from an MSigDB C8/M8 gene set name.

    Matching is heuristic: prefer known tissue tokens present in the name (uppercased),
    else the second underscore-separated token (common in many C8 names), else
    ``\"unknown\"``. ``organism`` is accepted for API symmetry; collection choice
    (C8 vs M8) is enforced separately.
    """
    _ = organism
    u = set_name.upper()
    for tok in _TISSUE_SUBSTRINGS:
        if tok in u:
            return tok.lower()
    parts = set_name.split("_")
    if len(parts) >= 2 and parts[1]:
        return re.sub(r"[^a-z0-9]+", "_", parts[1].lower()).strip("_") or "unknown"
    return "unknown"


def tissue_matches_set(set_name: str, organism: Organism, tissue_type: str) -> bool:
    """True if ``set_name`` is categorized as ``tissue_type`` (normalized lowercase)."""
    want = tissue_type.strip().lower()
    if not want:
        return False
    got = parse_celltype_set_name(set_name, organism)
    if got == want:
        return True
    return want in set_name.lower()


def filter_celltype_net_by_tissue(
    net: pd.DataFrame,
    organism: Organism,
    tissue_type: str,
) -> pd.DataFrame:
    """Keep rows whose ``source`` gene set matches ``tissue_type``."""
    if not {"source", "target"}.issubset(net.columns):
        raise ValueError("net must have columns 'source' and 'target'")
    sub = net[
        net["source"].astype(str).apply(lambda s: tissue_matches_set(s, organism, tissue_type))
    ].copy()
    if sub.empty:
        raise ValueError(
            f"No MSigDB cell-type sets left after tissue filter {tissue_type!r} for "
            f"organism={organism!r}. Call list_celltype_tissue_types() for options."
        )
    return sub.drop_duplicates(subset=["source", "target"]).reset_index(drop=True)


def _parse_gmt_text(gmt: str) -> pd.DataFrame:
    rows: list[tuple[str, str]] = []
    for line in gmt.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        name = parts[0]
        genes = parts[2:] if len(parts) > 2 else []
        for g in genes:
            g = g.strip()
            if g:
                rows.append((name, g))
    return pd.DataFrame(rows, columns=["source", "target"])


def load_msigdb_celltype_gmt(organism: Organism) -> pd.DataFrame:
    """Load vendored MSigDB C8 (human) or M8 (mouse) GMT as a long ``source``/``target`` table."""
    path = _DATA_DIR / _CELLTYPE_GMT[organism]
    return _parse_gmt_text(path.read_text(encoding="utf-8"))


def load_msigdb_celltype_net(organism: Organism, tissue_type: str) -> pd.DataFrame:
    """Load vendored MSigDB C8/M8 and filter by ``tissue_type``."""
    net = load_msigdb_celltype_gmt(organism)
    return filter_celltype_net_by_tissue(net, organism, tissue_type)


def list_celltype_tissue_types(organism: Organism) -> list[str]:
    """List normalized tissue tags available in the vendored MSigDB C8/M8 collection."""
    net = load_msigdb_celltype_gmt(organism)
    return list_celltype_tissue_types_from_net(net, organism)


def list_celltype_tissue_types_from_net(net: pd.DataFrame, organism: Organism) -> list[str]:
    """Sorted unique normalized tissues parsed from ``source`` names."""
    names = net["source"].astype(str).unique()
    tags = {parse_celltype_set_name(n, organism) for n in names}
    tags.discard("unknown")
    return sorted(tags)


def cluster_mean_expression(
    X: NDArray[np.floating] | sparse.csr_matrix,
    labels: NDArray[np.integer],
    var_names: list[str] | pd.Index,
    *,
    drop_noise: bool = True,
) -> pd.DataFrame:
    """Per-cluster mean of ``X`` (obs x genes); index = cluster id, columns = ``var_names``."""
    if sparse.issparse(X):
        Xd = X.toarray().astype(np.float32)
    else:
        Xd = np.asarray(X, dtype=np.float32)
    lab = np.asarray(labels, dtype=np.int64)
    ids = sorted(int(x) for x in np.unique(lab) if not (drop_noise and x < 0))
    cols = list(var_names)
    out = np.zeros((len(ids), Xd.shape[1]), dtype=np.float32)
    for i, cid in enumerate(ids):
        m = lab == cid
        out[i] = Xd[m].mean(axis=0)
    return pd.DataFrame(out, index=pd.Index(ids, name="cluster"), columns=cols)


def ulm_cluster_pseudobulk(
    adata: ad.AnnData,
    cluster_labels: NDArray[np.integer],
    net: pd.DataFrame,
    *,
    tmin: int = 5,
    verbose: bool = False,
) -> pd.DataFrame:
    """Decoupler ULM on cluster pseudo-bulk; returns score matrix (clusters x gene sets)."""
    mean_df = cluster_mean_expression(adata.X, cluster_labels, adata.var_names, drop_noise=True)
    obs = pd.DataFrame(index=mean_df.index.astype(str))
    pbs = ad.AnnData(
        np.asarray(mean_df.values, dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=mean_df.columns),
    )
    dc.mt.ulm(pbs, net, tmin=tmin, verbose=verbose)
    return pbs.obsm["score_ulm"].copy()


def ulm_layers(
    adata: ad.AnnData,
    cluster_layers: list[NDArray[np.integer]],
    net: pd.DataFrame,
    *,
    tmin: int = 5,
    verbose: bool = False,
) -> list[pd.DataFrame]:
    """Run :func:`ulm_cluster_pseudobulk` for each EVoC layer."""
    return [
        ulm_cluster_pseudobulk(adata, np.asarray(layer), net, tmin=tmin, verbose=verbose)
        for layer in cluster_layers
    ]


def best_evoc_layer_by_margin(
    scores_per_layer: list[pd.DataFrame],
    *,
    tau: float = 0.25,
) -> tuple[int, dict]:
    """Pick EVoC layer index maximizing mean top-vs-second gene-set margin per cluster."""
    layer_scores: list[float] = []
    for scores in scores_per_layer:
        arr = np.asarray(scores.values, dtype=np.float64)
        if arr.size == 0:
            layer_scores.append(0.0)
            continue
        row_max = np.partition(arr, -1, axis=1)[:, -1]
        if arr.shape[1] >= 2:
            row_second = np.partition(arr, -2, axis=1)[:, -2]
            margin = row_max - row_second
        else:
            margin = row_max
        layer_scores.append(
            float(np.mean(margin[margin > tau])) if np.any(margin > tau) else float(np.mean(margin))
        )
    best = int(np.argmax(layer_scores))
    return best, {"layer_scores": layer_scores, "tau": tau}


def cluster_to_celltype_from_scores(
    scores: pd.DataFrame,
    *,
    min_score: float = 0.0,
) -> dict[int, str]:
    """Map cluster id (row index as int) to best gene set name; low scores -> ``ambiguous``."""
    out: dict[int, str] = {}
    for row in scores.index:
        try:
            cid = int(row)
        except ValueError:
            continue
        rowv = scores.loc[row].astype(float)
        top = rowv.idxmax()
        if float(rowv[top]) < min_score:
            out[cid] = "ambiguous"
        else:
            out[cid] = str(top)
    return out


def add_progeny_ulm(
    adata: ad.AnnData,
    *,
    organism: Organism,
    tmin: int = 5,
    verbose: bool = False,
) -> None:
    """Run decoupler ULM on PROGENy and write voxel-level pathway scores.

    Uses ``decoupler.op.progeny()`` to fetch the PROGENy prior weight matrix,
    then runs ``dc.mt.ulm()`` on the voxel expression matrix directly (not
    cluster pseudo-bulk), writing per-voxel scores.

    Writes:
    - ``adata.obsm['score_ulm_progeny']``: ``(n_voxels, n_pathways)`` float32
    - ``adata.uns['progeny_pathway_names']``: list[str] of pathway names

    Parameters
    ----------
    organism
        ``"human"`` or ``"mouse"``.
    tmin
        Minimum number of targets for a pathway to be retained.
    """
    import decoupler as dc
    import pandas as pd

    net = dc.op.progeny(organism=organism, top=500)
    dc.mt.ulm(adata, net, tmin=tmin, verbose=verbose)

    score_df = adata.obsm["score_ulm"]
    if isinstance(score_df, pd.DataFrame):
        scores = score_df.values.astype(np.float32)
        pathway_names = list(score_df.columns)
    else:
        scores = np.asarray(score_df, dtype=np.float32)
        pathway_names = [f"pw{i}" for i in range(scores.shape[1])]

    adata.obsm["score_ulm_progeny"] = scores
    adata.uns["progeny_pathway_names"] = pathway_names


def assign_voxel_celltypes(
    adata: ad.AnnData,
    layer_labels: NDArray[np.integer],
    scores: pd.DataFrame,
    *,
    min_score: float = 0.0,
) -> None:
    """Write ``obs['celltype_pred']`` using ``layer_labels`` (per voxel) and enrichment scores."""
    cmap = cluster_to_celltype_from_scores(scores, min_score=min_score)
    lab = np.asarray(layer_labels, dtype=np.int64)
    pred = []
    for i in range(len(lab)):
        c = int(lab[i])
        if c < 0:
            pred.append("noise")
        else:
            pred.append(cmap.get(c, "ambiguous"))
    adata.obs["celltype_pred"] = pd.Categorical(pred)


