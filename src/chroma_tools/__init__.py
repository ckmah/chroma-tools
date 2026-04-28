"""
chroma-tools: 3D STARmap spatial transcriptomics on SpatialData.
"""
from importlib import metadata

# Side effect: dask DataFrame .attrs for spatialdata PointsModel (dask-expr has none).
import chroma_tools._dask_spatialdata_compat  # noqa: F401
from chroma_tools import datasets, io, pl, pp, tl

__all__ = ["__version__", "io", "pp", "tl", "pl", "datasets"]

try:
    __version__ = metadata.version("chroma-tools")
except metadata.PackageNotFoundError:
    __version__ = "0.0.0"
