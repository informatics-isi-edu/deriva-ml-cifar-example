# Quick Start Guide

This guide gets the CIFAR-10 example set up and running: create a catalog, load
CIFAR into it, train the CNN, and analyze the results.

!!! note "You need a catalog"
    DerivaML tracks every run against a **catalog** — a versioned database that
    stores your data and the record of how each result was produced. You need
    one to run this example. If you don't have access to a Deriva server, run
    one locally with [deriva-docker](https://github.com/informatics-isi-edu/deriva-docker);
    your hostname is then `localhost`. New to these terms? See the
    [CIFAR10 walkthrough](https://github.com/informatics-isi-edu/deriva-ml-cifar-example/blob/main/CIFAR10.md)
    for a one-minute orientation.

## Step 1: Clone the example

```bash
git clone https://github.com/informatics-isi-edu/deriva-ml-cifar-example.git
cd deriva-ml-cifar-example
```

## Step 2: Initialize your environment

```bash
# Install uv if you haven't already — see https://docs.astral.sh/uv/

# Create the environment and install dependencies
uv sync

# PyTorch (required by the CIFAR-10 model)
uv sync --group=torch

# Notebook support (for the ROC analysis notebook)
uv sync --group=jupyter
uv run nbstripout --install
uv run deriva-ml-install-kernel
```

## Step 3: Set up Claude Code (optional)

If you use [Claude Code](https://claude.ai/code), you can connect the DerivaML
MCP server (Model Context Protocol — lets the assistant call catalog tools
directly) and install the two skills plugins. The full setup — connecting
`deriva-mcp-core` + `deriva-ml-mcp`, trusting the dev CA, and installing the
`deriva` / `deriva-ml` skill plugins — is in the
[README](https://github.com/informatics-isi-edu/deriva-ml-cifar-example#readme)
§"Set Up Claude Code". This step is optional; the example runs fine from the
CLI without it.

## Step 4: Authenticate with Deriva

```bash
uv run deriva-globus-auth-utils login --host <hostname>
```

This opens a browser for Globus authentication; credentials are cached locally.
Replace `<hostname>` with `localhost` (deriva-docker) or your server.

## Step 5: Load CIFAR-10 into a catalog

This creates a fresh catalog named `cifar10` and populates it with images,
ground-truth labels, and the versioned train/test datasets:

```bash
uv run load-cifar10 --hostname <hostname> --create-catalog cifar10 \
    --num-images 10000 --show-urls
```

It takes a few minutes. `--show-urls` prints a browsable catalog URL for each
dataset it creates. The loader also prints the dataset **RIDs** (the permanent
IDs Deriva assigns each record) — you'll need them in the next step. For how the
load works, see the
[CIFAR10 walkthrough](https://github.com/informatics-isi-edu/deriva-ml-cifar-example/blob/main/CIFAR10.md).

To load into an existing catalog instead of creating one, use
`--catalog-id <id>` in place of `--create-catalog cifar10`.

## Step 6: Point the configs at your catalog

The dataset configs in `src/configs/datasets.py` ship as empty placeholders —
fill each with a `DatasetSpecConfig(rid=..., version=...)` using the RIDs
`load-cifar10` just printed, and set `src/configs/deriva.py` to your hostname
and catalog id. See
[README §6](https://github.com/informatics-isi-edu/deriva-ml-cifar-example#readme)
for the exact procedure — this is the most common first-run snag. Commit the
config change before running (DerivaML records the git commit for provenance).

## Step 7: Train the model

```bash
# Validate config + connection without writing to the catalog
uv run deriva-ml-run +experiment=cifar10_quick dry_run=true

# Train (fast 3-epoch preset — good for a first run)
uv run deriva-ml-run +experiment=cifar10_quick

# Try a different preset
uv run deriva-ml-run +experiment=cifar10_default

# Run a learning-rate sweep (a named multirun)
uv run deriva-ml-run +multirun=lr_sweep

# Discover available configs, presets, and multiruns
uv run deriva-ml-run --list-configs

# Override host/catalog at the CLI (note: deriva-ml-run uses --host/--catalog,
# while load-cifar10 uses --hostname/--catalog-id)
uv run deriva-ml-run +experiment=cifar10_quick --host <hostname> --catalog <id>
```

## Step 8: Analyze results

```bash
# Run the ROC analysis notebook and upload results to the catalog
uv run deriva-ml-run-notebook notebooks/roc_analysis.ipynb
```

The notebook compares model predictions across experiments and generates ROC
curves. See the ROC section of the
[CIFAR10 walkthrough](https://github.com/informatics-isi-edu/deriva-ml-cifar-example/blob/main/CIFAR10.md#roc-analysis-notebook)
for details.

## Next steps

- [How the CNN plugs into DerivaML](creating-models.md)
- [How the ROC notebook works](creating-notebooks.md)
- [Understand the configuration system](../configuration/overview.md)
