# chroma-tools

**chroma-tools** is a Python library for 3D STARmap-style spatial transcriptomics on [SpatialData](https://spatialdata.scverse.org/). It provides I/O for molecule tables and Zarr, voxelization into a gene-by-volume grid, foreground masking, PCA and EVoC clustering, optional MSigDB/decoupler-based cell-type and hallmark scoring, patch-level summaries, and plotting helpers.

## Quick Start

```python
import chroma_tools as ch

sdata = ch.io.read_starmap("/path/to/data")
ch.tl.annotate(sdata, organism)
```

## Install

From the repository root (requires Python 3.11+):

```bash
uv sync
```

For local documentation builds, include the dev group:

```bash
uv sync --group dev
```

## Documentation site

This site is built with [Zensical](https://zensical.org/). Preview locally:

```bash
uv run zensical serve
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). A static build writes to `site/`:

```bash
uv run zensical build --clean
```

## Where to read next

- [Quickstart](quickstart.md) — minimal pipeline and one-shot `annotate`.
- [User Guide](user-guide/index.md) — how `chroma_tools` works, end-user + developer notes.
- [API](api.md) — module and function reference.
