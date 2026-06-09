from __future__ import annotations

from typing import Literal, cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from spatialdata import SpatialData

from chroma_tools import _constants as Ck
from chroma_tools.tl.spatial_outputs import evoc_layer_labels_key


def _as_numpy(x: object) -> np.ndarray:
    d = getattr(x, "compute", None)
    x2 = d() if callable(d) else x
    v = getattr(x2, "values", None)
    return np.asarray(v() if callable(v) else x2)


def _to_napari_image_data(x: object):
    """Best-effort conversion of SpatialData image element to napari-friendly data."""
    try:
        import xarray as xr  # type: ignore[import-not-found]
    except Exception:  # pragma: no cover
        xr = None  # type: ignore[assignment]

    if xr is not None and isinstance(x, xr.DataArray):
        return x.data

    try:
        if "scale0" in cast(object, x):  # type: ignore[operator]
            n0 = cast(object, x)["scale0"]  # type: ignore[index]
            img = getattr(n0, "image", None)
            if img is not None:
                return getattr(img, "data", img)
            return getattr(n0, "data", n0)
    except Exception:
        pass

    d = getattr(x, "data", None)
    return d if d is not None else x


def _to_napari_labels_data(x: object):
    """Best-effort conversion of SpatialData labels element to napari-friendly data."""
    try:
        import xarray as xr  # type: ignore[import-not-found]
    except Exception:  # pragma: no cover
        xr = None  # type: ignore[assignment]

    if xr is not None and isinstance(x, xr.DataArray):
        return x.data
    d = getattr(x, "data", None)
    return d if d is not None else x


def _import_napari():
    import importlib.util

    if importlib.util.find_spec("napari") is None:
        raise ImportError("napari is not installed. Install: uv sync --extra napari")
    import napari  # type: ignore[import-not-found]

    return napari


def _import_pyplot():
    import matplotlib.pyplot as plt

    return plt


def _clip_z(z: int, nz: int) -> int:
    if nz <= 0:
        return 0
    return int(np.clip(z, 0, nz - 1))


def _figure_axes(
    ax: Axes | None, *, figsize: tuple[float, float] | None
) -> tuple[Figure, Axes]:
    plt = _import_pyplot()
    if ax is None:
        fs = figsize if figsize is not None else (6.0, 6.0)
        fig, ax2 = plt.subplots(figsize=fs)
        return fig, ax2
    return ax.figure, ax  # type: ignore[return-value]


def _pathway_channel_zyx(
    sdata: SpatialData,
    channel: str,
    *,
    image_key: str,
    scale_index: Literal[0, 1] = 0,
) -> np.ndarray:
    """Extract a single channel volume ``(z,y,x)`` from a multi-channel image element."""
    img = sdata.images[image_key]
    scale_key = f"scale{int(scale_index)}"
    try:
        node = img.sel(c=channel)  # type: ignore[attr-defined]
        if scale_key in node:  # type: ignore[operator]
            node = node[scale_key]  # type: ignore[index]
        elif "scale0" in node:  # type: ignore[operator]
            node = node["scale0"]  # type: ignore[index]
        inner = getattr(node, "image", node)
        raw = _to_napari_image_data(inner)
        ar = _as_numpy(raw)
        if ar.ndim == 3:
            return ar
        if ar.ndim == 4 and ar.shape[0] == 1:
            return ar[0]
    except Exception:
        pass
    full = _as_numpy(_to_napari_image_data(img))
    if full.ndim != 4:
        raise ValueError(f"Expected image (c,z,y,x); got shape {full.shape}.")
    names = getattr(img, "coords", None)
    if names is not None and "c" in getattr(names, "dims", ()):
        cats = names["c"].values
        cats_list = [str(x) for x in np.asarray(cats).ravel()]
        if channel not in cats_list:
            raise KeyError(f"Channel {channel!r} not in image channel coords.")
        ci = cats_list.index(channel)
        return full[ci]
    raise KeyError(f"Could not select channel {channel!r} from {image_key!r}.")


def _squeeze_channel_zyx(vol: np.ndarray) -> np.ndarray:
    if vol.ndim == 4 and vol.shape[0] == 1:
        return vol[0]
    if vol.ndim == 3:
        return vol
    raise ValueError(f"Expected (z,y,x) or (1,z,y,x); got shape {vol.shape}.")


def _maybe_tight(fig: Figure, ax: Axes | None) -> None:
    if ax is None:
        fig.tight_layout()


def pca(
    sdata: SpatialData,
    z: int,
    *,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = (6.0, 6.0),
) -> Figure:
    """Matplotlib RGB slice of ``images['pca']`` at fixed ``z`` (axes order ``c,z,y,x``)."""
    raw = _to_napari_image_data(sdata.images[Ck.E_PCA])
    arr = _as_numpy(raw)
    if arr.ndim != 4:
        raise ValueError(f"Expected PCA (c,z,y,x); got shape {arr.shape}.")
    nz = int(arr.shape[1])
    zi = _clip_z(z, nz)
    slab = arr[:, zi, :, :]
    nch = min(3, int(slab.shape[0]))
    rgb = np.zeros((slab.shape[1], slab.shape[2], 3), dtype=np.float32)
    for c in range(nch):
        rgb[..., c] = slab[c]
    rgb = np.clip(rgb, 0.0, 1.0)
    fig, ax2 = _figure_axes(ax, figsize=figsize)
    ax2.clear()
    ax2.imshow(rgb, origin="upper", interpolation="nearest")
    ax2.set_title(f"PCA (RGB PCs 1-{nch}), z={zi}")
    ax2.set_axis_off()
    _maybe_tight(fig, ax)
    return fig


def evoc(
    sdata: SpatialData,
    z: int,
    *,
    level: int | None = None,
    key_clusters: str = Ck.E_CLUSTERS,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = (6.0, 6.0),
) -> Figure:
    """Matplotlib slice of EVoC cluster labels at fixed ``z``."""
    key = evoc_layer_labels_key(int(level)) if level is not None else key_clusters
    lab = _as_numpy(_to_napari_labels_data(sdata.labels[key]))
    if lab.ndim != 3:
        raise ValueError(f"Expected labels (z,y,x); got shape {lab.shape}.")
    zi = _clip_z(z, int(lab.shape[0]))
    fig, ax2 = _figure_axes(ax, figsize=figsize)
    ax2.clear()
    ax2.imshow(lab[zi], origin="upper", interpolation="nearest", cmap="turbo")
    ax2.set_title(f"EVoC ({key}), z={zi}")
    ax2.set_axis_off()
    _maybe_tight(fig, ax)
    return fig


def celltypes(
    sdata: SpatialData,
    z: int,
    *,
    key: str = Ck.E_CELL_TYPE,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = (6.0, 6.0),
) -> Figure:
    """Matplotlib slice of cell-type labels at fixed ``z``."""
    lab = _as_numpy(_to_napari_labels_data(sdata.labels[key]))
    if lab.ndim != 3:
        raise ValueError(f"Expected labels (z,y,x); got shape {lab.shape}.")
    zi = _clip_z(z, int(lab.shape[0]))
    fig, ax2 = _figure_axes(ax, figsize=figsize)
    ax2.clear()
    ax2.imshow(lab[zi], origin="upper", interpolation="nearest", cmap="tab20")
    ax2.set_title(f"Cell types ({key}), z={zi}")
    ax2.set_axis_off()
    _maybe_tight(fig, ax)
    return fig


def comp_grad(
    sdata: SpatialData,
    z: int,
    *,
    celltype: str,
    image_key: str = Ck.E_COMP_GRAD,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = (6.0, 6.0),
) -> Figure:
    """Matplotlib slice of composition-gradient magnitude for one cell type at fixed ``z``."""
    vol = _pathway_channel_zyx(sdata, celltype, image_key=image_key)
    zi = _clip_z(z, int(vol.shape[0]))
    fig, ax2 = _figure_axes(ax, figsize=figsize)
    ax2.clear()
    im = ax2.imshow(vol[zi], origin="upper", interpolation="nearest", cmap="inferno")
    ax2.set_title(f"Composition gradient — {celltype}, z={zi}")
    ax2.set_axis_off()
    if ax is None:
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    _maybe_tight(fig, ax)
    return fig


def progeny_grad(
    sdata: SpatialData,
    z: int,
    *,
    pathway: str,
    image_key: str = Ck.E_PROGENY_GRAD,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = (6.0, 6.0),
) -> Figure:
    """Matplotlib slice of GP gradient magnitude for one PROGENy pathway at fixed ``z``."""
    vol = _pathway_channel_zyx(sdata, pathway, image_key=image_key)
    zi = _clip_z(z, int(vol.shape[0]))
    fig, ax2 = _figure_axes(ax, figsize=figsize)
    ax2.clear()
    im = ax2.imshow(vol[zi], origin="upper", interpolation="nearest", cmap="inferno")
    ax2.set_title(f"Gradient magnitude — {pathway}, z={zi}")
    ax2.set_axis_off()
    if ax is None:
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    _maybe_tight(fig, ax)
    return fig


def gradient_quiver(
    sdata: SpatialData,
    z: int,
    *,
    channel: str,
    grad_key: str,
    fdr_threshold: float = 0.05,
    subsample: int = 1,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = (6.0, 6.0),
) -> Figure:
    """Matplotlib quiver of gradient direction on a 2D z-slice.

    Arrows show the (y, x) projection of the GP gradient vector, coloured by
    magnitude, drawn only at voxels where FDR < fdr_threshold.

    Parameters
    ----------
    channel
        Pathway or cell-type name matching ``uns["{grad_key}_names"]``.
    grad_key
        obsm key prefix, e.g. ``"progeny_grad"`` or ``"comp_grad"``.
    subsample
        Keep every Nth voxel for readability (1 = all significant voxels).
    """
    ad = sdata.tables[Ck.T_VOXELS]

    names = list(ad.uns.get(f"{grad_key}_names", []))
    if channel not in names:
        raise KeyError(f"{channel!r} not in uns['{grad_key}_names']: {names}")
    c = names.index(channel)

    iz = ad.obs["iz"].to_numpy(dtype=int)
    iy = ad.obs["iy"].to_numpy(dtype=int)
    ix = ad.obs["ix"].to_numpy(dtype=int)

    gy = np.asarray(ad.obsm[f"{grad_key}_y"], dtype=np.float32)[:, c]
    gx = np.asarray(ad.obsm[f"{grad_key}_x"], dtype=np.float32)[:, c]
    mag = np.asarray(ad.obsm[grad_key], dtype=np.float32)[:, c]
    fdr = np.asarray(ad.obsm[f"{grad_key}_fdr"], dtype=np.float32)[:, c]

    zi = _clip_z(z, int(iz.max()) + 1)
    mask = (iz == zi) & (fdr < fdr_threshold)
    idx = np.where(mask)[0][:: max(1, subsample)]

    u = ad.uns.get("chroma", {})
    gshp = u.get("grid_shape_zyx")

    fig, ax2 = _figure_axes(ax, figsize=figsize)
    ax2.clear()

    if gshp is not None:
        ny, nx_grid = int(gshp[1]), int(gshp[2])
        bg = np.zeros((ny, nx_grid), dtype=np.float32)
        bg[iy[iz == zi], ix[iz == zi]] = 0.15
        ax2.imshow(bg, origin="upper", cmap="gray", vmin=0, vmax=1, interpolation="nearest")

    if len(idx) > 0:
        sc = ax2.quiver(
            ix[idx], iy[idx],
            gx[idx], -gy[idx],
            mag[idx],
            cmap="inferno",
            angles="xy",
            scale_units="xy",
            scale=None,
        )
        if ax is None:
            fig.colorbar(sc, ax=ax2, fraction=0.046, pad=0.04, label="gradient magnitude")

    ax2.set_title(f"Gradient quiver — {channel} (FDR<{fdr_threshold}), z={zi}")
    ax2.set_axis_off()
    _maybe_tight(fig, ax)
    return fig


def gradient_significance(
    sdata: SpatialData,
    z: int,
    *,
    channel: str,
    grad_key: str,
    fdr_threshold: float = 0.05,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = (6.0, 6.0),
) -> Figure:
    """Matplotlib slice of -log10(FDR) for one gradient channel at fixed ``z``.

    Voxels above ``fdr_threshold`` are greyed out. Dashed contour drawn at the threshold.
    """
    ad = sdata.tables[Ck.T_VOXELS]

    names = list(ad.uns.get(f"{grad_key}_names", []))
    if channel not in names:
        raise KeyError(f"{channel!r} not in uns['{grad_key}_names']: {names}")
    c = names.index(channel)

    iz = ad.obs["iz"].to_numpy(dtype=int)
    iy = ad.obs["iy"].to_numpy(dtype=int)
    ix = ad.obs["ix"].to_numpy(dtype=int)
    fdr = np.asarray(ad.obsm[f"{grad_key}_fdr"], dtype=np.float32)[:, c]

    u = ad.uns.get("chroma", {})
    gshp = u.get("grid_shape_zyx")
    if gshp is None:
        raise KeyError("Missing chroma grid_shape_zyx.")
    nz, ny, nx_grid = int(gshp[0]), int(gshp[1]), int(gshp[2])
    zi = _clip_z(z, nz)

    grid = np.full((ny, nx_grid), np.nan, dtype=np.float32)
    log_fdr = -np.log10(np.clip(fdr, 1e-10, 1.0))
    slice_mask = iz == zi
    grid[iy[slice_mask], ix[slice_mask]] = log_fdr[slice_mask]

    fig, ax2 = _figure_axes(ax, figsize=figsize)
    ax2.clear()
    im = ax2.imshow(
        np.where(np.isnan(grid), 0, grid),
        origin="upper",
        interpolation="nearest",
        cmap="magma",
        vmin=0,
    )
    threshold_line = -np.log10(fdr_threshold)
    filled = np.nan_to_num(grid, nan=0.0)
    if filled.max() > threshold_line > 0:
        ax2.contour(
            filled, levels=[threshold_line], colors="white", linewidths=0.8, linestyles="--"
        )

    ax2.set_title(f"−log₁₀(FDR) — {channel}, z={zi}")
    ax2.set_axis_off()
    if ax is None:
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="−log₁₀(FDR)")
    _maybe_tight(fig, ax)
    return fig


def _add_napari_vectors(
    viewer: object,
    sdata: SpatialData,
    grad_key: str,
    *,
    fdr_threshold: float = 0.05,
    scale_factor: float = 1.0,
) -> None:
    """Add a napari Vectors layer for gradient direction of each channel."""
    ad = sdata.tables[Ck.T_VOXELS]
    for key in (f"{grad_key}_z", f"{grad_key}_y", f"{grad_key}_x", f"{grad_key}_fdr"):
        if key not in ad.obsm:
            return

    iz = ad.obs["iz"].to_numpy(dtype=np.float32)
    iy = ad.obs["iy"].to_numpy(dtype=np.float32)
    ix_arr = ad.obs["ix"].to_numpy(dtype=np.float32)

    gz = np.asarray(ad.obsm[f"{grad_key}_z"], dtype=np.float32)
    gy = np.asarray(ad.obsm[f"{grad_key}_y"], dtype=np.float32)
    gx = np.asarray(ad.obsm[f"{grad_key}_x"], dtype=np.float32)
    fdr = np.asarray(ad.obsm[f"{grad_key}_fdr"], dtype=np.float32)

    names = ad.uns.get(f"{grad_key}_names", [f"ch{i}" for i in range(gz.shape[1])])

    for c, name in enumerate(names):
        sig_mask = fdr[:, c] < fdr_threshold
        if not sig_mask.any():
            continue
        positions = np.stack(
            [iz[sig_mask], iy[sig_mask], ix_arr[sig_mask]], axis=1
        )
        directions = (
            np.stack([gz[sig_mask, c], gy[sig_mask, c], gx[sig_mask, c]], axis=1)
            * scale_factor
        )
        vec_data = np.stack([positions, directions], axis=1)
        getattr(viewer, "add_vectors")(
            vec_data,
            name=f"{grad_key}_{name}",
            edge_width=0.3,
            length=1.0,
        )


def view(
    sdata: SpatialData,
    *,
    include_counts: bool = False,
    include_foreground: bool = True,
    gradient_vectors: bool = False,
    fdr_threshold: float = 0.05,
) -> object:
    """Open napari viewer. Set ``gradient_vectors=True`` to add 3D gradient arrow layers."""
    napari = _import_napari()
    viewer = napari.Viewer()

    if include_foreground and Ck.E_FOREGROUND in sdata.labels:
        viewer.add_labels(
            _to_napari_labels_data(sdata.labels[Ck.E_FOREGROUND]), name="foreground"
        )  # type: ignore[arg-type]

    if Ck.E_CLUSTERS in sdata.labels:
        viewer.add_labels(
            _to_napari_labels_data(sdata.labels[Ck.E_CLUSTERS]), name="clusters"
        )  # type: ignore[arg-type]

    if Ck.E_CELL_TYPE in sdata.labels:
        viewer.add_labels(
            _to_napari_labels_data(sdata.labels[Ck.E_CELL_TYPE]), name="cell_type"
        )  # type: ignore[arg-type]

    if include_counts and Ck.E_COUNTS in sdata.images:
        viewer.add_image(
            _to_napari_image_data(sdata.images[Ck.E_COUNTS]),
            channel_axis=0,
            name="counts",
        )  # type: ignore[arg-type]

    if Ck.E_PCA in sdata.images:
        raw_pca = _to_napari_image_data(sdata.images[Ck.E_PCA])
        arr = _as_numpy(raw_pca)
        if arr.ndim == 4 and arr.shape[0] >= 3:
            rgb_vol = np.moveaxis(arr[:3], 0, -1)
            viewer.add_image(rgb_vol, rgb=True, name="pca")  # type: ignore[arg-type]
        else:
            viewer.add_image(raw_pca, channel_axis=0, name="pca")  # type: ignore[arg-type]

    def _inferno_multichannel(raw_data: object, *, name: str) -> None:
        layers = viewer.add_image(raw_data, channel_axis=0, name=name)  # type: ignore[arg-type]
        seq = layers if isinstance(layers, (list, tuple)) else (layers,)
        for lay in seq:
            lay.colormap = "inferno"

    if Ck.E_COMP_GRAD in sdata.images:
        _inferno_multichannel(
            _to_napari_image_data(sdata.images[Ck.E_COMP_GRAD]), name="comp_grad"
        )

    if Ck.E_PROGENY_GRAD in sdata.images:
        _inferno_multichannel(
            _to_napari_image_data(sdata.images[Ck.E_PROGENY_GRAD]), name="progeny_grad"
        )

    if gradient_vectors:
        ad = sdata.tables.get(Ck.T_VOXELS)
        if ad is not None:
            if "comp_grad_z" in ad.obsm:
                _add_napari_vectors(
                    viewer, sdata, "comp_grad", fdr_threshold=fdr_threshold
                )
            if "progeny_grad_z" in ad.obsm:
                _add_napari_vectors(
                    viewer, sdata, "progeny_grad", fdr_threshold=fdr_threshold
                )

    return viewer
