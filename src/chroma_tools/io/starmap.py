from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import dask.dataframe as dd
import numpy as np
import pandas as pd
from dask.array import from_array
from spatialdata import SpatialData, read_zarr
from spatialdata.models import Image3DModel, Labels3DModel, PointsModel

from chroma_tools import _constants as Ck
from chroma_tools._points_dask import ensure_points_transform

PathLike = Union[str, Path]


def read_starmap(
    path: PathLike,
    *,
    coord_cols: Optional[Mapping[str, str]] = None,
    feature_col: str = "Gene",
    blocksize: int = 64_000_000,
    n_partitions: int = 32,
    engine: str = "c",
) -> SpatialData:
    """Read a STARmap transcript table into SpatialData (``points[transcripts]``).

    Default column mapping uses ``X_um, Y_um, Z_um`` for coordinates and ``Gene`` for
    the feature. Extra CSV columns (e.g. FOV, cell_id) are kept on the Dask
    DataFrame. Points are stored under ``points['transcripts']``.

    Parameters
    ----------
    path
        Path to a CSV (or other ``dd.read_csv``-supported) file.
    coord_cols
        If given, map ``"x"``, ``"y"``, ``"z"`` to your column names. Unspecified
        keys keep the STARmap defaults above.
    feature_col
        Column name for the gene or feature identifier, renamed to ``"gene"``.
    blocksize, n_partitions
        Dask read chunking: ``repartition`` to at least ``n_partitions`` for parallelism.

    Returns
    -------
    spatialdata.SpatialData
        Object with ``points`` only.

    Raises
    ------
    FileNotFoundError
        If ``path`` is not a file.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))

    m: dict[str, str] = {
        "x": "X_um",
        "y": "Y_um",
        "z": "Z_um",
    }
    if coord_cols is not None:
        for a in ("x", "y", "z"):
            if a in coord_cols:
                m[a] = coord_cols[a]  # type: ignore[assignment]

    ddf: dd.DataFrame = dd.read_csv(  # type: ignore[assignment]
        str(path),
        blocksize=blocksize,
        assume_missing=True,
        dtype=object,
        engine=engine,
    )
    if ddf.npartitions < n_partitions:
        ddf = ddf.repartition(npartitions=n_partitions)

    ddf2 = ddf.rename(
        columns={m["x"]: "x", m["y"]: "y", m["z"]: "z", feature_col: "gene"},
    )
    ddf2 = ddf2.assign(
        x=ddf2["x"].astype("float64"),
        y=ddf2["y"].astype("float64"),
        z=ddf2["z"].astype("float64"),
        gene=ddf2["gene"].astype(str).astype("category"),
    )
    parsed = PointsModel.parse(ddf2, feature_key="gene", sort=True)
    ensure_points_transform(parsed)
    return SpatialData(
        points={Ck.T_POINTS: parsed},
    )


def write_zarr(
    sdata: SpatialData,
    path: PathLike,
    *,
    overwrite: bool = False,
    save_rasters: bool = True,
    max_raster_bytes: int = 2_000_000_000,
) -> None:
    """Write transcript points and tables to a zarr store.

    Image and label rasters, when present, can be saved in a ``<stem>_rasters.npz`` sidecar
    for :func:`read_starmap_zarr` to restore. Disable for huge volumes to avoid OOM
    when materializing arrays.

    Parameters
    ----------
    sdata
        ``SpatialData`` to persist. Typically contains ``points``/``tables``; images and
        labels are optional and handled via the sidecar when under size limits.
    path
        Output zarr path (created or replaced when ``overwrite`` is true).
    overwrite
        If false and ``path`` exists, raise; if true, replace the store.
    save_rasters
        If true and rasters are small enough, write ``<stem>_rasters.npz``.
    max_raster_bytes
        Approximate size cap (main image/label arrays) before skipping the sidecar.
    """
    out = Path(path)
    if out.exists():
        if not overwrite:
            raise FileExistsError(
                f"{out} already exists. Set overwrite=True to replace, or use a new path."
            )
        if out.is_dir():
            shutil.rmtree(out)
        else:
            out.unlink()
    rasters: dict[str, np.ndarray] = {}
    for k, x in sdata.images.items():
        rasters[f"image__{k}"] = np.ascontiguousarray(x.data.compute(), dtype=np.float32)
        cvals = x.coords["c"].values
        rasters[f"c_coords__{k}"] = np.array([str(v) for v in cvals], dtype=object)
    for k, x in sdata.labels.items():
        rasters[f"label__{k}"] = np.ascontiguousarray(x.data.compute(), dtype=np.uint32)
    if save_rasters and rasters:
        # Only count main arrays, not c_coords (small) metadata arrays.
        nb = sum(
            int(a.nbytes) for n, a in rasters.items() if n.startswith(("image__", "label__"))
        )
        if nb < max_raster_bytes:
            np.savez_compressed(out.parent / f"{out.stem}_rasters.npz", **rasters)
    el: dict[str, Any] = {}
    if sdata.points is not None and len(sdata.points) > 0:
        el["points"] = dict(sdata.points)
    if sdata.tables is not None and len(sdata.tables) > 0:
        el["tables"] = dict(sdata.tables)
    # SpatialData.__init__ does not accept a root attrs kwarg; chroma is not persisted in zarr here.
    sub = SpatialData(**el)
    sub.write(out, overwrite=overwrite)  # type: ignore[call-arg]


def read_starmap_zarr(path: PathLike) -> SpatialData:
    """Load ``SpatialData`` from zarr, optionally reattaching rasters from a sidecar.

    If ``<path.parent>/<path.stem>_rasters.npz`` exists (from :func:`write_zarr`), image
    and label layers are reconstructed as lazy Dask arrays on the object.

    Parameters
    ----------
    path
        Zarr directory or file path for :func:`spatialdata.read_zarr`.

    Returns
    -------
    spatialdata.SpatialData
    """
    p = Path(path)
    s = read_zarr(str(p))
    side = p.parent / f"{p.stem}_rasters.npz"
    if not side.is_file():
        return s  # type: ignore[no-any-return]
    raw = np.load(side, allow_pickle=True)
    for k in raw.files:
        if k.startswith("c_coords__"):
            continue
        if k.startswith("image__"):
            name = k.removeprefix("image__")
            arr = np.ascontiguousarray(raw[k], dtype=np.float32)
            cc_key = f"c_coords__{name}"
            c_raw = np.atleast_1d(np.asarray(raw[cc_key], dtype=object))
            c_coords = [str(x) for x in c_raw.ravel().tolist()]
            _, nz, ny, nx = (int(d) for d in arr.shape)
            ch = (1, min(8, nz), min(32, ny), min(32, nx))
            d = from_array(arr, chunks=ch)
            s.images[name] = Image3DModel.parse(  # type: ignore[call-arg]
                d, dims=("c", "z", "y", "x"), c_coords=c_coords, chunks=ch
            )
        elif k.startswith("label__"):
            name = k.removeprefix("label__")
            arr = np.ascontiguousarray(raw[k], dtype=np.uint32)
            chl = arr.shape
            d = from_array(arr, chunks=chl)
            s.labels[name] = Labels3DModel.parse(d, dims=("z", "y", "x"), chunks=chl)  # type: ignore[call-arg]
    return s  # type: ignore[no-any-return]


def from_molecules_dataframe(
    df: pd.DataFrame,
    *,
    feature_key: str = "gene",
) -> SpatialData:
    """Build ``points['transcripts']`` from an in-memory long-format table.

    Intended for small tables, tests, and prototyping. The DataFrame is converted to
    a single-partition Dask table and parsed with :class:`spatialdata.models.PointsModel`.

    Parameters
    ----------
    df
        Must include ``"x"``, ``"y"``, ``"z"``, and a column given by ``feature_key``.
    feature_key
        Column name of the gene (or feature), stored as a categorical ``"gene"`` column.

    Returns
    -------
    spatialdata.SpatialData
        With ``points`` only.

    Raises
    ------
    KeyError
        If ``feature_key`` is missing from ``df``.
    """
    if feature_key not in df.columns:
        raise KeyError(f"Column {feature_key!r} not in DataFrame")
    t = df.assign(
        x=df["x"].astype("float64"),
        y=df["y"].astype("float64"),
        z=df["z"].astype("float64"),
        gene=df[feature_key].astype(str).astype("category"),
    )[["x", "y", "z", "gene"]]
    ddf = dd.from_pandas(t, npartitions=1)
    parsed = PointsModel.parse(ddf, feature_key="gene", sort=True)
    ensure_points_transform(parsed)
    return SpatialData(points={Ck.T_POINTS: parsed})
