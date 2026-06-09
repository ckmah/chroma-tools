"""Materialize voxel-level SpatialData raster elements for visualization."""

import numpy as np
import pandas as pd
from dask.array import from_array
from spatialdata import SpatialData
from spatialdata.models import Image3DModel, Labels3DModel

from chroma_tools import _constants as Ck
from chroma_tools._sdata_attrs import chroma_section


def evoc_layer_labels_key(layer_index: int) -> str:
    return f"evoc_L{layer_index}"


def _image_scale_factors(nz: int, ny: int, nx: int, *, preferred: int = 4) -> list[int]:
    if nz >= preferred and ny >= preferred and nx >= preferred:
        return [preferred]
    return []


def _labels_element_to_numpy(labels_elem: object) -> np.ndarray:
    try:
        import xarray as xr
    except ImportError:  # pragma: no cover
        xr = None  # type: ignore[misc,assignment]
    x = labels_elem
    if xr is not None and isinstance(x, xr.DataArray):
        block = x.data
        if hasattr(block, "compute"):
            block = block.compute()
        return np.asarray(block)
    d = getattr(x, "data", None)
    if d is not None:
        if hasattr(d, "compute"):
            d = d.compute()
        return np.asarray(d)
    return np.asarray(x)


def _parse_labels3d_from_volume(vol: np.ndarray) -> object:
    d_r = from_array(vol, chunks=vol.shape)
    return Labels3DModel.parse(d_r, dims=("z", "y", "x"), chunks=vol.shape)  # type: ignore[call-arg]


def _raster_uint32_volume(
    iz: np.ndarray,
    iy: np.ndarray,
    ix: np.ndarray,
    labels_per_voxel: np.ndarray,
    *,
    grid_shape_zyx: tuple[int, int, int],
) -> np.ndarray:
    """Dense ``uint32`` ``(z,y,x)``: background ``0``, label ``k`` stored as ``k+1``."""
    nz, ny, nx = grid_shape_zyx
    lab = np.asarray(labels_per_voxel, dtype=np.int32).ravel()
    z = np.asarray(iz, dtype=np.int64).ravel()
    y = np.asarray(iy, dtype=np.int64).ravel()
    x = np.asarray(ix, dtype=np.int64).ravel()
    if not (lab.shape[0] == z.shape[0] == y.shape[0] == x.shape[0]):
        raise ValueError("iz/iy/ix and labels length mismatch.")
    out = np.zeros((nz, ny, nx), dtype=np.uint32)
    codes = np.where(lab >= 0, lab + 1, 0).astype(np.uint32, copy=False)
    out[z, y, x] = codes
    return out


def write_evoc_layer_labels(sdata: SpatialData, *, key_table: str = Ck.T_VOXELS) -> None:
    """Write ``labels['evoc_L{k}']`` for each EVoC layer array on the voxel table."""
    ad = sdata.tables[key_table]
    layers = ad.uns.get("evoc_cluster_layers")
    if not layers:
        return
    u = chroma_section(sdata)
    gshp = u.get("grid_shape_zyx")
    if gshp is None:
        raise KeyError("Missing chroma grid_shape_zyx.")
    nz, ny, nx = (int(gshp[0]), int(gshp[1]), int(gshp[2]))
    iz = ad.obs["iz"].to_numpy()
    iy = ad.obs["iy"].to_numpy()
    ix = ad.obs["ix"].to_numpy()
    keys: list[str] = []
    for k, layer_vec in enumerate(layers):
        vol = _raster_uint32_volume(
            iz,
            iy,
            ix,
            np.asarray(layer_vec, dtype=np.int32),
            grid_shape_zyx=(nz, ny, nx),
        )
        key = evoc_layer_labels_key(k)
        sdata.labels[key] = _parse_labels3d_from_volume(vol)
        keys.append(key)
    ad.uns["evoc_layer_label_keys"] = keys


def sync_clusters_label_to_best_evoc_layer(
    sdata: SpatialData,
    best_layer_index: int,
    *,
    key_clusters: str = Ck.E_CLUSTERS,
) -> None:
    """Make ``labels['clusters']`` match ``labels['evoc_L{best_layer_index}']`` when present."""
    src_key = evoc_layer_labels_key(best_layer_index)
    if src_key not in sdata.labels:
        return
    arr = _labels_element_to_numpy(sdata.labels[src_key]).astype(np.uint32, copy=False)
    sdata.labels[key_clusters] = _parse_labels3d_from_volume(arr.copy())


def write_cell_type_labels(sdata: SpatialData, *, key_table: str = Ck.T_VOXELS) -> None:
    """Write ``labels['cell_type']``: ``1..K`` category codes, ``0`` ambiguous/noise."""
    ad = sdata.tables[key_table]
    if "celltype_pred" not in ad.obs:
        raise KeyError("Missing obs['celltype_pred'].")
    u = chroma_section(sdata)
    gshp = u.get("grid_shape_zyx")
    if gshp is None:
        raise KeyError("Missing chroma grid_shape_zyx.")
    nz, ny, nx = (int(gshp[0]), int(gshp[1]), int(gshp[2]))
    cat = pd.Categorical(ad.obs["celltype_pred"])
    codes = cat.codes.astype(np.int32, copy=False)
    mapped = np.where(codes >= 0, codes + 1, 0).astype(np.uint32, copy=False)
    iz = ad.obs["iz"].to_numpy()
    iy = ad.obs["iy"].to_numpy()
    ix = ad.obs["ix"].to_numpy()
    vol = np.zeros((nz, ny, nx), dtype=np.uint32)
    vol[iz, iy, ix] = mapped
    sdata.labels[Ck.E_CELL_TYPE] = _parse_labels3d_from_volume(vol)
    ad.uns["cell_type_categories"] = list(cat.categories.astype(str))
