# DerivaML CIFAR-10 Example

A complete, runnable example of training a **CIFAR-10 CNN with DerivaML**, with
full reproducibility tracking: data loading, model training, hyperparameter
sweeps, and ROC analysis.

**DerivaML** is a Python library for reproducible ML workflows. Instead of
keeping your data as a folder of files and training on it directly, it keeps
your images, labels, and the record of every run in a **catalog** — a versioned
database that captures where everything came from (its *provenance*), so any
result can be reproduced later. Your training loop stays ordinary PyTorch;
DerivaML wraps around it. If you know CIFAR-10 and CNNs but are new to DerivaML,
start with **[CIFAR10.md](CIFAR10.md)**, whose "DerivaML in one minute" section
maps the core concepts onto ML terms you already know.

This repo is the **reference example** — a real worked project (a 2-layer CNN
classifier, the `cifar10` catalog loader, hydra-zen configs, and a ROC notebook)
that you study and run. To start a *new* project from a clean skeleton instead,
use the [`deriva-ml-model-template`](https://github.com/informatics-isi-edu/deriva-ml-model-template) —
this is the example you read, not the one you fork.

## Documentation

**[View Full Documentation](docs/index.md)**

Quick links:
- [CIFAR10 walkthrough](CIFAR10.md) - the guided intro; start here if you're new to DerivaML
- [Quick Start Guide](docs/getting-started/quick-start.md) - set up and run the example
- [Environment Setup](docs/getting-started/environment-setup.md) - detailed setup instructions
- [Creating a New Model](docs/getting-started/creating-models.md) - how the CNN plugs into DerivaML
- [Creating a New Notebook](docs/getting-started/creating-notebooks.md) - how the ROC notebook works
- [Configuration Guide](docs/configuration/overview.md) - the hydra-zen config model
- [Coding Guidelines](docs/reference/coding-guidelines.md) - best practices and standards

## What's Included

- Python-first configuration using hydra-zen (no YAML)
- CLI entry points via `deriva-ml-run` and `deriva-ml-run-notebook`
- An example model (CIFAR-10 CNN) with 7 configuration variants
- Experiment presets and named multirun configurations
- A ROC analysis notebook with hydra-zen configuration
- GitHub Actions for automated versioning and documentation

## Quick Start

> **Note:** Running models requires access to a DerivaML catalog. If you don't
> have access to an existing Deriva server, you can run one locally with
> [deriva-docker](https://github.com/informatics-isi-edu/deriva-docker) — see
> **[Local Catalog with deriva-docker](docs/getting-started/deriva-docker-setup.md)**
> for a step-by-step walkthrough, including the patches the stack currently
> needs in order to build.

### 1. Clone This Example

Clone this repository to study and run the worked CIFAR-10 example:

```bash
git clone https://github.com/informatics-isi-edu/deriva-ml-cifar-example.git
cd deriva-ml-cifar-example
```

To start a **new** project from a clean skeleton instead, create a repository from the [`deriva-ml-model-template`](https://github.com/informatics-isi-edu/deriva-ml-model-template): [Creating a repository from a template](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-repository-from-a-template).

### 2. Initialize Environment

```bash
# Create environment and install dependencies
uv sync

# PyTorch (required by the CIFAR-10 model)
uv sync --group=torch

# Notebook support (for the ROC analysis notebook)
uv sync --group=jupyter
uv run nbstripout --install
uv run deriva-ml-install-kernel
```

> **Forking this to build your own project?** If you create your own repository
> from it, enable GitHub Pages for the docs site: **Settings > Pages >
> Build and deployment**, set **Source** to **"GitHub Actions"**. The
> `publish-docs.yml` workflow then deploys the docs on each push to `main`.

### 3. Set Up Claude Code (Optional)

If using [Claude Code](https://claude.ai/code), connect to a DerivaML MCP server and install the two skills plugins (`deriva` for generic catalog operations, `deriva-ml` for ML workflows).

**Connect the MCP server.** The MCP server stack is split into two pieces: [`deriva-mcp-core`](https://github.com/informatics-isi-edu/deriva-mcp-core) (catalog/schema/vocabulary tools) plus the [`deriva-ml-mcp`](https://github.com/informatics-isi-edu/deriva-ml-mcp) plugin (DerivaML domain tools — datasets, executions, features, assets). When you stand up a [deriva-docker](https://github.com/informatics-isi-edu/deriva-docker) localhost stack, both ship together as the `deriva-mcp-test` service at `https://localhost/mcp` over HTTP with OAuth.

Register the connection with Claude Code:

```bash
claude mcp add -t http dev-localhost https://localhost/mcp \
    --client-id deriva-mcp --callback-port 8080
```

Verify with `claude mcp list` — the entry should show `dev-localhost: https://localhost/mcp (HTTP) - ✓ Connected`. The `deriva-mcp` client-id is pre-registered with the Credenza auth service in the deriva-docker deployment; `--callback-port 8080` is where Claude listens for the OAuth callback.

**Trust the dev-localhost CA.** Claude Code's MCP HTTP transport runs in Node.js, which has its own CA bundle and won't trust the deriva-docker self-signed cert by default. Without this step, the connection fails with a TLS error:

```bash
# Extract the CA from the running container
mkdir -p ~/.config/deriva
docker cp deriva-mcp-test:/usr/local/share/ca-certificates/deriva-dev-ca.crt \
    ~/.config/deriva/deriva-dev-ca.crt
```

Then add to your workspace's `.claude/settings.local.json`:

```json
{
  "env": {
    "NODE_EXTRA_CA_CERTS": "/Users/<you>/.config/deriva/deriva-dev-ca.crt"
  }
}
```

The first MCP call after this opens an OAuth consent page in your browser; approve once and the bearer token is cached.

For non-dockerized setups (native install, production HTTP, or stdio with a local credential), see the [`deriva-mcp-core` deployment guide](https://github.com/informatics-isi-edu/deriva-mcp-core/blob/main/docs/deployment-guide.md).

**Install the skills plugins.** Both plugins share one marketplace:

```
/plugin marketplace add informatics-isi-edu/deriva-plugins
/plugin install deriva
/plugin install deriva-ml
```

`deriva` covers generic Deriva catalog operations (schema, vocabulary, query patterns, Chaise display); `deriva-ml` adds the DerivaML domain layer (dataset lifecycle, executions, features, experiments, Hydra-zen configs, model development). The `deriva-ml` plugin assumes `deriva` is loaded for cross-references — install both.

To pick up new plugin versions automatically, enable `"autoUpdate": true` for the `deriva-plugins` marketplace entry in `~/.claude/settings.json` and restart Claude Code. Otherwise rerun `/plugin install deriva` and `/plugin install deriva-ml` when a release ships.

For checking versions of the underlying components (deriva-py, deriva-mcp-core, deriva-ml, deriva-ml-mcp), the troubleshooting skills cover it:

- `/deriva:troubleshoot-deriva-errors` — versioning for the foundation (deriva-py, deriva-mcp-core, `deriva` plugin)
- `/deriva-ml:troubleshoot-execution` — versioning for the DerivaML layer (deriva-ml, deriva-ml-mcp, `deriva-ml` plugin)

### 4. Authenticate

Which client you use depends on how the server authenticates.

**Globus-backed servers** (most hosted Deriva deployments):

```bash
uv run deriva-globus-auth-utils login --host <hostname>
```

**Keycloak/Credenza servers**, including a local
[deriva-docker](docs/getting-started/deriva-docker-setup.md) stack:

```bash
uv run deriva-credenza-auth-utils --host <hostname> login --refresh
```

Both open a browser flow and cache credentials under `~/.deriva`. Verify with
`uv run deriva-credenza-auth-utils --host <hostname> --pretty get-session`
(global options must precede the subcommand).

### 5. Load CIFAR-10 into a catalog

The example model needs CIFAR-10 data and dataset definitions in your catalog.

**Prerequisites:** none beyond `uv` and a Deriva localhost instance.
The CIFAR-10 archive (~170 MB) is downloaded automatically from the
Toronto open mirror on first run and cached at
`~/.cache/deriva-ml-model-template/`. That download can be slow and prints no
progress, so the loader may appear to hang for many minutes after the catalog
banner; confirm it is still working with
`du -sh ~/.cache/deriva-ml-model-template/`.

```bash
# Create a fresh catalog and load 10K images (good for first-time setup)
uv run load-cifar10 \
    --hostname <hostname> --create-catalog cifar10_test --num-images 10000

# Or load into an existing catalog
uv run load-cifar10 \
    --hostname <hostname> --catalog-id <id> --num-images 10000
```

The loader runs in phases and can be controlled with
`--phase {all,schema,register,upload,datasets,cleanup}` (default `all`).
You can run phases individually to resume after a partial failure or to
inspect intermediate results:

- **`register`** — Execution 1: samples source PNGs into a stable local cache
  and registers them as a by-reference File dataset named `cifar10_source`
  (no bytes uploaded to the catalog, only URL + MD5 + length).
- **`upload`** — Execution 2: consumes the `cifar10_source` File dataset as an
  Input and uploads each image as an `Image` asset + `Image_Classification`
  feature. Because the same execution holds the source dataset as Input and the
  `Image` assets as Output, source→image provenance is recorded and traversable.
- **`datasets`** — builds the training dataset hierarchy (Complete, Split,
  Training, Testing, Small variants, Labeled splits, etc.).
- **`cleanup`** — removes the local source cache. Pass `--keep-source-cache` to
  skip this step and avoid re-downloading/re-decoding on a subsequent run.

```bash
# Run a single phase (e.g. after a partial failure)
uv run load-cifar10 \
    --hostname <hostname> --catalog-id <id> --phase register

# Keep the local source cache after a full run
uv run load-cifar10 \
    --hostname <hostname> --create-catalog cifar10_test --num-images 10000 \
    --keep-source-cache
```

The loader prints the catalog ID and the RID of every dataset it creates
(`Complete`, `Training`, `Small_Labeled_Split`, etc.). **Save these RIDs** —
you need them for the next step.

### 6. Update configs for your catalog

`src/configs/datasets.py` ships with **empty placeholders** — no RIDs, because
RIDs are catalog-specific and would be stale on any clone. After running
`load-cifar10`, fill each empty list with a `DatasetSpecConfig(rid=..., version=...)`.

The loader prints the **RID** of every dataset it creates, but not the version.
Read the versions back from the catalog:

```bash
uv run python -c "
from deriva_ml import DerivaML
ml = DerivaML('<hostname>', <catalog-id>)
for d in ml.find_datasets():
    print(d.dataset_rid, d.current_version, sorted(d.dataset_types))"
```

Note that `load-cifar10` does not release the datasets it creates, so these are
development versions (`0.1.0.post1.devN`) and every dataset reports
`is_dirty() == True`. `DatasetSpecConfig.version` is required, so pin those
values as-is; if you want stable semantic versions, release the datasets first
and pin the result.

For example, `datasets_store([], name="cifar10_complete")` becomes:

```python
datasets_store(
    with_description(
        [DatasetSpecConfig(rid="<your-rid>", version="<your-version>")],
        "Complete CIFAR-10 corpus.",
    ),
    name="cifar10_complete",
)
```

Also set `default_dataset` (the no-override default) to your most-used dataset —
`cifar10_small_labeled_split` is the recommended dev default. Map each config
name to the dataset the loader created:

| Config name | Loader output |
|---|---|
| `cifar10_complete` | `Complete` |
| `cifar10_split` | `Split` (canonical Toronto train/test partition, produced by `split_dataset(selection_fn=...)`) |
| `cifar10_training` | child `Training` of `Split` |
| `cifar10_testing` | child `Testing` of `Split` |
| `cifar10_small_training` | `Small_Training` (stratified `subsample()` of `Training`; no parent Split) |
| `cifar10_small_testing` | `Small_Testing` (stratified `subsample()` of `Testing`; no parent Split) |
| `cifar10_labeled_split` | `Labeled_Split` |
| `cifar10_labeled_training` | child `Training` of `Labeled_Split` |
| `cifar10_labeled_testing` | child `Testing` of `Labeled_Split` |
| `cifar10_small_labeled_split` | `Small_Labeled_Split` |
| `cifar10_small_labeled_training` | child `Training` of `Small_Labeled_Split` |
| `cifar10_small_labeled_testing` | child `Testing` of `Small_Labeled_Split` |

Note: there is no `cifar10_small_split`. `Small_Training` and
`Small_Testing` are sibling `subsample()` outputs of the same
execution, with no parent `Small_Split` dataset.

For multi-environment setups, create a `src/configs/dev/` directory and register
parallel `*_<env>` configs there rather than editing the defaults — the example
model uses `cifar10_small_labeled_split`, so the corresponding `*_<env>` variant
is the minimum you'd need to override.

Also point `src/configs/deriva.py` at your hostname and catalog ID, **or**
override at the CLI: `--host <hostname> --catalog <id>`.

### 7. Run

> **Commit before running.** DerivaML records the git commit hash for
> provenance. Uncommitted changes raise a warning and pollute the audit
> trail of any run that uses them.

```bash
# Run the example model with defaults
uv run deriva-ml-run

# Dry run (no catalog writes)
uv run deriva-ml-run dry_run=true

# Use an experiment preset
uv run deriva-ml-run +experiment=cifar10_quick

# Named multirun
uv run deriva-ml-run +multirun=quick_vs_extended

# Show available configs
uv run deriva-ml-run --list-configs

# Run a notebook
uv run deriva-ml-run-notebook notebooks/roc_analysis.ipynb

# Override host/catalog from command line
uv run deriva-ml-run --host localhost --catalog 45 +experiment=cifar10_quick
```

## Project Layout

```
.
├── pyproject.toml                  # Project metadata and dependencies
├── Experiments.md                  # Registry of defined experiments
├── CLAUDE.md                       # Claude Code project instructions
├── src/
│   ├── configs/                    # Hydra-zen configurations (Python, no YAML)
│   │   ├── base.py                 # Base DerivaModelConfig
│   │   ├── deriva.py               # Catalog connection settings
│   │   ├── datasets.py             # Dataset specifications
│   │   ├── assets.py               # Asset RID configurations
│   │   ├── workflow.py             # Workflow definitions
│   │   ├── cifar10_cnn.py          # Model variant configs
│   │   ├── experiments.py          # Experiment presets
│   │   ├── multiruns.py            # Named multirun configurations
│   │   └── roc_analysis.py         # ROC analysis notebook config
│   ├── models/                     # Model implementations
│   │   └── cifar10_cnn.py          # CIFAR-10 CNN model
│   └── scripts/                    # Data loading scripts
│       └── load_cifar10.py         # CIFAR-10 dataset loader
├── notebooks/
│   └── roc_analysis.ipynb          # ROC curve analysis notebook
└── docs/                           # Documentation (auto-published)
    └── design/                     # Design docs (plan before you build)
        ├── experiment/             #   per-experiment designs (<slug>.md)
        ├── dataset/                #   per-dataset designs
        ├── feature/                #   per-feature designs
        └── model/                  #   per-model designs
```

## Versioning

Create version tags before significant runs (DerivaML records the git commit for provenance):

```bash
uv run bump-version patch   # Bug fixes
uv run bump-version minor   # New features
uv run bump-version major   # Breaking changes
```

## CIFAR-10 Example

See [CIFAR10.md](CIFAR10.md) for the guided walkthrough (concepts, the load process, and dataset/model details), or the [CIFAR-10 reference page](docs/reference/cifar10-example.md) for the loader-flag and model-variant reference.

## Using Claude Code with DerivaML

With the MCP server connected and the `deriva` + `deriva-ml` skills plugins installed (see step 3), you can interact with catalogs through natural language and get guided workflows for common tasks. Skills auto-trigger based on context, or you can invoke them directly with `/deriva:<skill-name>` for generic catalog operations (e.g. `/deriva:getting-started`, `/deriva:manage-vocabulary`) and `/deriva-ml:<skill-name>` for ML workflows (e.g. `/deriva-ml:dataset-lifecycle`, `/deriva-ml:experiment-lifecycle`, `/deriva-ml:new-model`).

To see what's available, ask Claude *"help with deriva"* or run `/deriva:help` / `/deriva-ml:help` — these list the skills in each plugin organized by task: environment setup, catalog structure, data management, running experiments, and troubleshooting.

## Further Reading

- [Full Documentation](docs/index.md)
- [DerivaML Library](https://informatics-isi-edu.github.io/deriva-ml/) - Core library documentation
- [DerivaML User Guide](https://deriva-ml.readthedocs.io/) - Tutorials, concepts, and API reference
- [Hydra-zen](https://mit-ll-responsible-ai.github.io/hydra-zen/) - Configuration framework
