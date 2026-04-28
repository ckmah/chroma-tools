# User Guide

This section explains how `chroma_tools` works (in a scikit-learn-style narrative), with progressive disclosure: start with the “what/why”, then details, and a **Developer notes** subsection for implementation specifics.

## Read this first

- [Full pipeline: `annotate`](annotate.md)

## Core steps

- [Foreground selection: `foreground`](foreground.md)
- [Linear embedding: `pca`](pca.md)
- [Clustering/embedding: `cluster_embed` (EVoC)](evoc.md)

## Annotation and patch-level metrics

- [Cell-type scoring: MSigDB C8/M8 + decoupler GSEA](celltype-gsea.md)
- [Hallmark scoring: MSigDB H](hallmarks.md)
- [Patch summaries: composition + pathway means](patches.md)
- [Spatial shift metrics: composition and pathway](spatial-shift.md)

