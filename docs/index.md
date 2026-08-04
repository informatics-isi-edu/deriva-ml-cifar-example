# DerivaML CIFAR-10 Example

A complete, runnable example of training a **CIFAR-10 CNN with DerivaML** —
data loading, model training, hyperparameter sweeps, and ROC analysis, all
tracked for reproducibility. If you know CIFAR-10 and CNNs but are new to
DerivaML, this documentation walks you through setting it up and running it,
and explains what DerivaML adds along the way.

## New to DerivaML?

DerivaML is a Python library for reproducible ML workflows. Instead of keeping
your data as a folder of files and training on it directly, DerivaML keeps your
images, labels, and the record of every run in a **catalog** — a versioned
database that records where everything came from (its *provenance*), so any
result can be reproduced later. Your training loop stays ordinary PyTorch;
DerivaML wraps around it.

**Start with [the CIFAR10 walkthrough](https://github.com/informatics-isi-edu/deriva-ml-cifar-example/blob/main/CIFAR10.md)**,
whose "DerivaML in one minute" section maps the five core concepts (catalog,
asset, feature, dataset, execution) onto ML terms you already know. This
documentation assumes that orientation.

## What's in this example

- A 2-layer CIFAR-10 CNN (`src/models/cifar10_cnn.py`) with **7 hyperparameter
  variants**
- The `load-cifar10` loader that creates and populates a catalog with CIFAR
  images, ground-truth labels, and versioned train/test datasets
- Python-first **hydra-zen** configuration (compose model + dataset +
  hyperparameters at the command line; no YAML) in `src/configs/`
- **Experiment presets** and named **multirun** (sweep) configurations
- A **ROC analysis notebook** (`notebooks/roc_analysis.ipynb`)
- CLI entry points `deriva-ml-run` and `deriva-ml-run-notebook`
- GitHub Actions for automated versioning and documentation

> Want to build your own project from a clean skeleton instead of studying this
> filled-in example? Use the
> [`deriva-ml-model-template`](https://github.com/informatics-isi-edu/deriva-ml-model-template) —
> this repo is the example you read, not the one you fork.

## Quick Links

- [Quick Start Guide](getting-started/quick-start.md) — set up and run the example
- [Environment Setup](getting-started/environment-setup.md) — `uv`, dependency groups, auth
- [Creating a New Model](getting-started/creating-models.md) — how the CNN plugs into DerivaML
- [Creating a New Notebook](getting-started/creating-notebooks.md) — how the ROC notebook works
- [Configuration Guide](configuration/overview.md) — the hydra-zen config model

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) for dependency management
- Git and a GitHub account
- Access to a DerivaML **catalog** — an existing Deriva server, or run one
  locally with [deriva-docker](https://github.com/informatics-isi-edu/deriva-docker)

## Project Layout

```
.
├── pyproject.toml                  # Project metadata and dependencies
├── CIFAR10.md                      # The CIFAR-10 walkthrough (start here)
├── CLAUDE.md                       # Claude Code project instructions
├── src/
│   ├── configs/                    # Hydra-zen configurations (Python, no YAML)
│   │   ├── base.py                 # Base DerivaML config
│   │   ├── deriva.py               # Catalog connection settings
│   │   ├── datasets.py             # Dataset specifications (RIDs + versions)
│   │   ├── assets.py               # Asset RID configurations
│   │   ├── workflow.py             # Workflow definitions
│   │   ├── cifar10_cnn.py          # CNN model function + 7 hyperparameter configs
│   │   ├── experiments.py          # Experiment presets (model + dataset)
│   │   ├── multiruns.py            # Named multirun (sweep) configurations
│   │   ├── roc_analysis.py         # ROC notebook config
│   │   └── dataset_generation.py   # Dataset-generation script config
│   ├── models/                     # Model implementations
│   │   ├── cifar10_cnn.py          # The 2-layer CNN + training loop
│   │   ├── cifar10_classes.py      # The 10 CIFAR class names
│   │   └── model_protocol.py       # The interface a model must implement
│   └── scripts/                    # The load-cifar10 loader (4 staged modules)
│       └── load_cifar10.py         # Loader orchestrator + CLI
├── notebooks/
│   └── roc_analysis.ipynb          # ROC analysis notebook
└── docs/                           # This documentation (auto-published)
```

## Related Resources

- [DerivaML Documentation](https://informatics-isi-edu.github.io/deriva-ml/)
- DerivaML MCP server (Model Context Protocol — lets an AI assistant like
  Claude Code call catalog tools directly):
  [`deriva-mcp-core`](https://github.com/informatics-isi-edu/deriva-mcp-core)
  (catalog/schema tools) plus the
  [`deriva-ml-mcp`](https://github.com/informatics-isi-edu/deriva-ml-mcp)
  plugin (DerivaML domain tools)
- [Hydra-zen Documentation](https://mit-ll-responsible-ai.github.io/hydra-zen/)
