"""Workflow configurations.

Configuration Group: ``workflow``
---------------------------------
A :class:`~deriva_ml.execution.Workflow` describes the computational pipeline
behind a run — its name, a human-readable description, and one or more
workflow types — and automatically captures Git provenance (repository URL,
commit checksum, version) when an execution starts. The runner selects one
with ``workflow=<name>``.

REQUIRED: a config named ``default_workflow`` must be registered in this group.
It is used when no ``workflow`` override is supplied.

``workflow_type`` may be a single string or a list of strings for multi-faceted
categorization (e.g. ``["Training", "Image Classification"]``).

Example usage:
    # Use default workflow
    uv run deriva-ml-run

    # Use a specific workflow
    uv run deriva-ml-run workflow=cifar10_cnn
"""

from hydra_zen import store, builds

from deriva_ml.execution import Workflow

# ---------------------------------------------------------------------------
# Workflow Configurations
# ---------------------------------------------------------------------------

# CIFAR-10 CNN workflow - default for this template
Cifar10CNNWorkflow = builds(
    Workflow,
    name="CIFAR-10 2-Layer CNN",
    workflow_type=["Training", "Image Classification"],
    description="""
Train a 2-layer convolutional neural network on CIFAR-10 image data.

## Architecture
- **Conv Layer 1**: 3 → 32 channels, 3×3 kernel, ReLU, MaxPool 2×2
- **Conv Layer 2**: 32 → 64 channels, 3×3 kernel, ReLU, MaxPool 2×2
- **FC Layer**: 64×8×8 → 128 hidden units → 10 classes

## Features
- Configurable architecture (channel sizes, hidden units, dropout)
- Training with Adam optimizer and cross-entropy loss
- Automatic data loading from DerivaML datasets via `restructure_assets()`
- Outputs: model weights (`.pt`) and training log

## Expected Performance
~60-70% test accuracy with default parameters on CIFAR-10.
""".strip(),
    populate_full_signature=True,
)

# ROC Analysis workflow - for notebook-based analysis
ROCAnalysisWorkflow = builds(
    Workflow,
    name="ROC Curve Analysis",
    workflow_type=["Analysis", "Evaluation"],
    description="""
Generate ROC curves and evaluation metrics from model prediction probabilities.

## Overview
Compares model predictions across multiple experiments by analyzing
test_predictions.csv output files containing per-image class probabilities.

## Outputs
- Per-class ROC curves with AUC scores
- Multi-class macro/micro average ROC
- Comparison plots across experiments
""".strip(),
    populate_full_signature=True,
)


# ---------------------------------------------------------------------------
# Register with Hydra-Zen Store
# ---------------------------------------------------------------------------

workflow_store = store(group="workflow")

# REQUIRED: default_workflow - used when no workflow is specified
workflow_store(Cifar10CNNWorkflow, name="default_workflow")

# Additional workflow configurations
workflow_store(Cifar10CNNWorkflow, name="cifar10_cnn")
workflow_store(ROCAnalysisWorkflow, name="roc_analysis")
