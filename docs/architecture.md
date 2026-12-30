## Vulcan Architecture and Directory Overview

This file summarizes the overall architecture and directory structure of the Vulcan project.

- Core code is under `src/vulcan/`, organized by domain:
  - `vulcan.framework`: training framework (models, datasets, losses, optimizers, representations, etc.).
  - `vulcan.lang`: language and code parsing/analysis.
  - `vulcan.cli`: command-line entry points for training/validation/benchmark/export.
- Top-level helper directories:
  - `tools/`: thin CLI wrappers calling `vulcan.cli.*`.
  - `scripts/`: drivers for the experiments reported in the paper.
  - `tests/`: test directories mirroring package structure.
  - `docs/`: user and developer documentation.

The claim-to-driver table in the top-level README maps each experiment in the paper to its driver script and configuration.

