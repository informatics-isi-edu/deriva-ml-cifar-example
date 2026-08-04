# Configuration Overview

DerivaML uses [hydra-zen](https://mit-ll-responsible-ai.github.io/hydra-zen/) for configuration management. This provides a Python-first approach to configuration - no YAML files needed.

## Why Hydra-Zen?

- **Python-first**: Configurations are Python code with type hints and IDE support
- **Composable**: Mix and match configuration groups at runtime
- **Reproducible**: Configurations are serialized and tracked with your results
- **Flexible**: Override any parameter from the command line

## Configuration Architecture

```
src/configs/
├─ __init__.py          # Loads all config modules
├─ base.py              # Base DerivaML config
├─ deriva.py            # DerivaML connection settings
├─ datasets.py          # Dataset specifications (RIDs + versions)
├─ assets.py            # Asset RID configurations
├─ workflow.py          # Workflow metadata
├─ cifar10_cnn.py       # Model function + hyperparameter variants
├─ experiments.py       # Experiment presets
├─ multiruns.py         # Named multirun (sweep) configurations
└─ roc_analysis.py      # ROC notebook configuration
```

## Key Concepts

### Configuration Groups

A **config group** is one swappable dimension of a run — which catalog, which
dataset, which model hyperparameters — and you pick one named option from each
group at launch (e.g. `model_config=cifar10_quick datasets=cifar10_labeled_split`).
Each group has multiple named configurations. The example's actual groups and
some of their configs:

| Group | Purpose | Example configs (real) |
|-------|---------|-----------------|
| `deriva_ml` | Catalog connection | `default_deriva` |
| `datasets` | Input data specification | `cifar10_labeled_split`, `cifar10_small_labeled_split` |
| `assets` | Input assets (weights, etc.) | `default_asset`, `no_assets` |
| `model_config` | Model hyperparameters | `cifar10_quick`, `cifar10_extended`, `cifar10_regularized` |
| `workflow` | Workflow metadata | `cifar10_cnn`, `roc_analysis` |
| `experiment` | Preset combinations | `cifar10_quick`, `cifar10_default`, `cifar10_extended` |

### The `builds()` Function

The `builds()` function creates a structured configuration from a function or class:

```python
from hydra_zen import builds
from models.my_model import my_model

# Create a configuration that captures the function signature
MyModelConfig = builds(
    my_model,
    learning_rate=1e-3,
    epochs=10,
    populate_full_signature=True,  # Include all parameters
    zen_partial=True,              # Create partial function
)
```

### The `store()` Function

The `store()` function registers configurations with Hydra:

```python
from hydra_zen import store

# Create a store for a specific group
model_store = store(group="model_config")

# Register configurations
model_store(MyModelConfig, name="default")
model_store(MyModelConfig, epochs=50, name="extended")
```

### Defaults and Overrides

Each configuration file specifies defaults using `hydra_defaults`:

```python
hydra_defaults = [
    "_self_",
    {"deriva_ml": "default_deriva"},
    {"datasets": "default_dataset"},
]
```

Override at runtime:

```bash
# Use a different config from a group
uv run deriva-ml-run datasets=testing

# Override a specific field
uv run deriva-ml-run model_config.epochs=100

# Combine multiple overrides
uv run deriva-ml-run datasets=testing model_config=extended
```

### Inspecting Configuration

Three distinct operations — keep them separate:

```bash
# List the config-group menu (ignores overrides)
uv run deriva-ml-run --list-configs

# Show the fully resolved config a run would use, without executing
uv run deriva-ml-run --cfg job

# Resolve AND validate against the live catalog (still no catalog writes)
uv run deriva-ml-run +experiment=<name> dry_run=true
```

`deriva-ml-run` forwards every
[Hydra command-line flag](https://hydra.cc/docs/advanced/hydra-command-line-flags/)
(including `--info config|defaults|defaults-tree|plugins|searchpath|all`).
`deriva-ml-run-notebook` supports `--list-configs`, `--info <mode>`, and
`--cfg <mode>` as render-only inspection (it does not forward arbitrary
flags).

## Next Steps

- [Configuration Groups](groups.md) - Detailed guide to each group
- [Notebook Configuration](notebooks.md) - Simplified API for notebooks
- [Experiments](experiments.md) - Creating experiment presets
