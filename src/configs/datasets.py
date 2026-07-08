"""Dataset Configurations.

This module declares the *names* of dataset groups the experiments and
notebooks reference. Each entry is intentionally **empty by default** — the
checked-in template ships without RIDs because RIDs are catalog-specific and
would be stale on any fresh clone.

After running ``load-cifar10`` against your own catalog, fill in the RIDs and
versions printed by the loader (or read them with
``ml.find_datasets()``). Two recommended patterns:

1. **Edit this file in place.** Replace each empty list with a
   ``DatasetSpecConfig(rid=..., version=...)``. Wrap with
   ``with_description(..., "...")`` if you want a description that appears in
   ``deriva-ml-run --info``.

2. **Add a per-environment override.** Create
   ``src/configs/dev/datasets_<env>.py`` registering ``<name>_<env>`` configs
   in the same ``datasets`` group, then select on the CLI:
   ``deriva-ml-run datasets=cifar10_small_labeled_split_<env>`` (see
   ``dev/datasets_localhost.py`` for a worked example).

The empty defaults pass config validation but will fail at execution time
("Dataset '' not found") — which is the desired behavior: a fresh clone must
not silently run against someone else's RIDs.

Configuration Group: ``datasets``
"""

from hydra_zen import store
from deriva_ml.dataset import DatasetSpecConfig  # noqa: F401  (re-exported for users editing this file)
from deriva_ml.execution import with_description  # noqa: F401

datasets_store = store(group="datasets")

# -----------------------------------------------------------------------------
# Empty placeholders — fill in for your catalog before running.
# -----------------------------------------------------------------------------
# Example (after running load-cifar10):
#
#   datasets_store(
#       with_description(
#           [DatasetSpecConfig(rid="28FA", version="0.21.0")],
#           "Complete CIFAR-10 dataset (10,000 images).",
#       ),
#       name="cifar10_complete",
#   )

# -----------------------------------------------------------------------------
# Catalog: localhost / catalog 3 (schema ``cifar10``). RIDs + versions below were
# produced by ``load-cifar10 --create-catalog cifar10`` on 2026-06-29 and released
# to 0.2.0 on 2026-06-30. See tacit-knowledge.md tk-001. Regenerate for a different
# catalog by re-running the loader and replacing rid= / version= here.
# -----------------------------------------------------------------------------
datasets_store(
    with_description(
        [DatasetSpecConfig(rid="5MCR", version="0.2.0")],
        "Complete CIFAR-10 corpus: 10,000 labeled images (5k train + 5k test), all 10 classes.",
    ),
    name="cifar10_complete",
)

# -----------------------------------------------------------------------------
# Original Toronto split — 50K training / 10K test_batch
#
# Training images and test images come from *different* Toronto source batches.
# Use this family when you want to train on the full 50K training set and
# evaluate against the official 10K test_batch (the "standard" CIFAR-10 split).
# Both halves carry ground-truth labels in the Toronto distribution.
# -----------------------------------------------------------------------------
datasets_store(
    with_description(
        [DatasetSpecConfig(rid="67YA", version="0.2.0")],
        "Toronto standard split parent (50k-train / 10k-test structure) over the loaded images.",
    ),
    name="cifar10_split",
)
datasets_store(
    with_description(
        [DatasetSpecConfig(rid="67YG", version="0.2.0")],
        "Toronto training partition (labeled) of the standard split.",
    ),
    name="cifar10_training",
)
datasets_store(
    with_description(
        [DatasetSpecConfig(rid="67YT", version="0.2.0")],
        "Toronto test_batch partition (labeled) of the standard split.",
    ),
    name="cifar10_testing",
)

# Note: ``cifar10_small_split`` is intentionally absent. The parent
# ``Small_Split`` dataset was dropped in the v1.42 migration —
# ``Small_Training`` and ``Small_Testing`` are now sibling subsample()
# outputs of the same execution, discoverable via that execution's
# outputs rather than via a parent dataset. See
# ``deriva-ml/docs/superpowers/specs/2026-06-01-split-partition-tag-and-subsample-design.md``.
datasets_store(
    with_description(
        [DatasetSpecConfig(rid="6VGG", version="0.2.0")],
        "Stratified subsample of the training partition for rapid dev iteration.",
    ),
    name="cifar10_small_training",
)
datasets_store(
    with_description(
        [DatasetSpecConfig(rid="6WG6", version="0.2.0")],
        "Stratified subsample of the test partition for rapid dev iteration.",
    ),
    name="cifar10_small_testing",
)

# -----------------------------------------------------------------------------
# Training-derived holdout split — 80/20 (or 400/100) of training images only
#
# Both the training and testing partitions are drawn from the 50K Toronto
# training images; the test_batch images are *not* used here. Created by
# split_dataset() with a fixed seed (42). Use this family for cross-validation
# workflows, ROC analysis, or experiments where the test_batch must stay
# unseen for final evaluation.
# -----------------------------------------------------------------------------
datasets_store(
    with_description(
        [DatasetSpecConfig(rid="6XGW", version="0.2.0")],
        "Training-derived 80/20 holdout split parent (seed 42); test_batch kept unseen.",
    ),
    name="cifar10_labeled_split",
)
datasets_store(
    with_description(
        [DatasetSpecConfig(rid="6XH6", version="0.2.0")],
        "Training partition of the labeled 80/20 holdout split (ground truth on both halves).",
    ),
    name="cifar10_labeled_training",
)
datasets_store(
    with_description(
        [DatasetSpecConfig(rid="6XHG", version="0.2.0")],
        "Held-out partition of the labeled 80/20 holdout split (ground truth on both halves).",
    ),
    name="cifar10_labeled_testing",
)

datasets_store(
    with_description(
        [DatasetSpecConfig(rid="77AP", version="0.2.0")],
        "Small labeled holdout split parent — eval-ready, for fast iteration.",
    ),
    name="cifar10_small_labeled_split",
)
datasets_store(
    with_description(
        [DatasetSpecConfig(rid="77AW", version="0.2.0")],
        "Training partition of the small labeled holdout split.",
    ),
    name="cifar10_small_labeled_training",
)
datasets_store(
    with_description(
        [DatasetSpecConfig(rid="77B6", version="0.2.0")],
        "Held-out partition of the small labeled holdout split.",
    ),
    name="cifar10_small_labeled_testing",
)

# -----------------------------------------------------------------------------
# Special-case configs (always empty by design)
# -----------------------------------------------------------------------------

# Notebooks (e.g., ROC analysis) that consume asset RIDs, not datasets.
datasets_store([], name="no_datasets")

# Script-only experiments that manage their own data.
datasets_store([], name="none")

# REQUIRED: ``default_dataset`` is used when no dataset override is specified.
# Plain list (no with_description) so it stays a ListConfig that merges with the
# BaseConfig — see /deriva-ml:write-hydra-config. Points at the small labeled
# split (eval-ready, fast) — the example's recommended dev-iteration default.
datasets_store(
    [DatasetSpecConfig(rid="77AP", version="0.2.0")],
    name="default_dataset",
)
