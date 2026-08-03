# CIFAR-10 Example

The template includes a complete CIFAR-10 CNN example demonstrating the full DerivaML workflow: data loading, model training, hyperparameter sweeps, and ROC analysis.

## Quick Start

```bash
# Load data into catalog
uv run load-cifar10 --host <hostname> --catalog_id <id> --num_images 500

# Train the model
uv run deriva-ml-run +experiment=cifar10_quick

# Run a learning rate sweep
uv run deriva-ml-run +multirun=lr_sweep

# Analyze results with ROC curves
uv run deriva-ml-run-notebook notebooks/roc_analysis.ipynb
```

## Dataset Types

The CIFAR-10 example includes multiple dataset configurations:

| Type | Source of test partition | Use Case |
|------|--------------------------|----------|
| `cifar10_small_labeled_split` | 20% holdout of training images | Quick experiments, ROC analysis (recommended) |
| `cifar10_labeled_split` | 20% holdout of training images | Full experiments, ROC analysis |
| `cifar10_split` | Toronto test_batch (official) | Full training on official 50K/10K split (use `cifar10_small_training` / `cifar10_small_testing` for the small subsample variant) |

Both families carry ground-truth labels in the Toronto distribution. The distinction is *which images* form the test partition:

- **`*_labeled_split`** — test partition is a held-out 20% of the 50K training images (created by `split_dataset()`). Use for ROC analysis, cross-validation, or when you want the official test_batch reserved for final evaluation.
- **`*_split`** — test partition is the official Toronto test_batch (10K images from a separate source). Use when you want results comparable to the standard CIFAR-10 benchmark.

## Loader Walkthrough

`load-cifar10` (`src/scripts/load_cifar10.py`) turns raw CIFAR-10 image
files into a fully-provenanced DerivaML catalog: image assets that carry
ground-truth labels, grouped into the versioned datasets the model trains
and evaluates on. This section explains how it does that — both so you can
read the catalog it produces and so you can adapt the loader to your own
data.

### The data's journey, end to end

A single CIFAR-10 image travels through four stages before it's ready to
train on:

```
Toronto archive (.tar.gz of pickles)
        │  Stage 1 (schema): create/connect the catalog, declare the
        │                    domain model — Image asset table, class
        │                    vocabulary, classification feature, dataset
        │                    + workflow types
        ▼
raw PNG in a local cache            e.g. ~/.cache/.../cifar10_source/train/train_frog_42.png
        │  Stage 2 (register): sample a class-balanced subset, write PNGs
        │                      to a stable cache, register them BY REFERENCE
        │                      as a "File" dataset — no pixel bytes uploaded
        ▼
File row (tag:// URL → local path)   Execution 1: "CIFAR_Source_Registration"
        │  Stage 3 (upload): read those File rows, upload the actual pixel
        │                    bytes as Image ASSETS, attach a ground-truth
        │                    classification feature to each
        ▼
Image asset + label feature          Execution 2: "CIFAR_Image_Upload"
        │  Stage 4 (datasets): query the Image rows, partition by
        │                      train/test, assemble the versioned dataset
        │                      hierarchy (Complete, Split, Labeled_Split,
        │                      small subsamples)
        ▼
Versioned Datasets the model consumes
```

The four stages map one-to-one to `--phase` values and to a single-purpose
module each. Each module is a worked example of one DerivaML pattern you'd
reuse when writing a loader for your own data:

| Stage (`--phase`) | Module | Pattern demonstrated |
|---|---|---|
| `schema` | [`_cifar10_schema.py`](src/scripts/_cifar10_schema.py) | Catalog + schema setup: create or connect the catalog, then declare the domain model — asset table, vocabulary, feature, and the workflow/dataset types the later stages tag with |
| `register` | [`_cifar10_register.py`](src/scripts/_cifar10_register.py) | Source-image registration: class-balanced sampling → stable cache → `add_files` registers the PNGs as a by-reference `File` dataset (`cifar10_source`). This is the loader's first execution |
| `upload` | [`_cifar10_upload.py`](src/scripts/_cifar10_upload.py) | File-dataset consumption + upload: consume the `File` dataset as an execution Input, upload the `Image` assets, attach a classification feature to each. This is the loader's second execution |
| `datasets` | [`_cifar10_datasets.py`](src/scripts/_cifar10_datasets.py) | Dataset assembly: query the uploaded `Image` rows, partition by attribute, and build the nested dataset hierarchy with derived holdout splits |

Run them together (`--phase all`, the default) for a normal load, or one at
a time to resume after a partial failure — see the design choices below for
why running them in isolation works.

### Why register first, then upload? (the two-execution pattern)

The single most important thing to understand about this loader is that it
ingests data in **two executions**, not one:

1. **Execution 1 — `CIFAR_Source_Registration`** registers the sampled PNGs
   *by reference*. It creates `File` rows that point at the local cached
   files via `tag://` URLs — **no pixel bytes are copied into the catalog's
   object store.** The output is a `File` dataset (`cifar10_source`) whose
   `train/` and `test/` children mirror the Toronto split.
2. **Execution 2 — `CIFAR_Image_Upload`** consumes that `File` dataset as an
   **Input**, reads the referenced pixels, and uploads them as `Image`
   **assets** (this is the step that actually stores bytes), attaching a
   ground-truth label feature to each.

Why split it this way instead of just uploading the images directly?
**Provenance.** Because the source `File` dataset is a declared *Input* of
the upload execution and the `Image` assets are its *Outputs*, the catalog
records a real, traversable edge:

```
source File dataset  ──input──▶  upload execution  ──output──▶  Image assets
```

Anyone (or any tool) can later ask an `Image` asset "where did you come
from?" and walk back through the upload execution to the exact registered
source files — and from there to the code and parameters that produced them.
A one-shot upload would store the pixels but leave that lineage unrecorded.
This is the DerivaML pattern for *"data that already exists on disk becomes
catalog assets with their origin preserved"*, and the loader exists partly
to demonstrate it.

### Other design choices worth knowing

**Stages are independent — each reads back from the catalog.** No stage
relies on in-memory state handed down from an earlier one. When you run
`--phase upload` in isolation, it re-discovers the source `File` dataset
with `ml.find_datasets(dataset_types=["CIFAR_Source"])`; the `datasets`
stage queries `Image` rows and their features directly. That's what makes
`load-cifar10 --phase <stage>` resumable against any catalog where the
earlier stages already ran, even from a fresh process.

**The class is encoded in each filename.** Uploaded files are named
`<partition>_<class>_<original_stem>.png` (e.g. `train_frog_42.png`). This
is deliberate: it lets the labeling step recover an image's class *from the
catalog state* rather than from a variable held in memory during the upload
loop, and it lets the `datasets` stage split train from test on the filename
prefix — keeping every stage independent of the others.

**By-reference inputs need `materialize=False`.** The source `File` dataset's
rows carry `tag://` local-path URLs, not object-store (`hatrac`) URLs.
Consuming it as an execution Input therefore uses
`DatasetSpec(materialize=False)` — the default (`True`) would try to
byte-fetch those `tag://` URLs through bag materialization and fail. The
upload stage resolves the `tag://` URLs to local paths itself.

### Reusing for your own data

The four stage modules are the seams you replace. Lines marked
`# DOMAIN: replace for your data` flag the exact edit points inside each
module:

1. Replace `_cifar10_source.py` — the data-source layer (downloads the
   archive, samples and writes PNGs into a stable cache, writes
   `labels.csv`) — with code that produces your own source files.
2. Adjust `_cifar10_schema.py` to declare your domain model: an asset table
   for your data type, vocabularies for your categories and dataset types,
   and a feature for whatever labels apply.
3. Adjust `_cifar10_register.py` to stage your source files into the cache
   and register them as a by-reference `File` dataset (Execution 1).
4. Adjust `_cifar10_upload.py` to consume that `File` dataset as an Input
   (Execution 2) and upload your data, using a naming or metadata convention
   that lets the features and datasets be derived from catalog state.
5. Adjust `_cifar10_datasets.py` to assemble the dataset hierarchy that
   matches your experimental design.

The orchestrator (`load_cifar10.py`) stays a thin CLI shim — you only edit
it to update the stage imports and the summary-banner labels.

## Model

The CIFAR-10 example uses a 2-layer CNN (`src/models/cifar10_cnn.py`) for image classification.

**Architecture:** Conv2d(3, C1) → ReLU → MaxPool → Conv2d(C1, C2) → ReLU → MaxPool → Linear(C2×8×8, hidden) → ReLU → Linear(hidden, 10)

**Data flow:** Downloads dataset as BDBag → `restructure_assets()` creates ImageFolder layout → torchvision DataLoader → training/evaluation → saves weights + prediction CSV as execution assets.

### Model Configs

Defined in `src/configs/cifar10_cnn.py`:

| Config | Channels | Hidden | Epochs | LR | Notes |
|--------|----------|--------|--------|------|-------|
| `default_model` | 32→64 | 128 | 10 | 1e-3 | Standard training |
| `cifar10_quick` | 32→64 | 128 | 3 | 1e-3 | Fast validation |
| `cifar10_large` | 64→128 | 256 | 20 | 1e-3 | More capacity |
| `cifar10_regularized` | 32→64 | 128 | 20 | 1e-3 | Dropout 0.25, weight decay 1e-4 |
| `cifar10_fast_lr` | 32→64 | 128 | 15 | 1e-2 | Fast convergence |
| `cifar10_slow_lr` | 32→64 | 128 | 30 | 1e-4 | Stable convergence |
| `cifar10_extended` | 64→128 | 256 | 50 | 1e-3 | Best accuracy, full regularization |
| `cifar10_test_only` | 32→64 | 128 | — | — | Load weights, evaluate only |

### Experiment Presets

Defined in `src/configs/experiments.py`:

| Experiment | Model Config | Dataset | Purpose |
|-----------|-------------|---------|---------|
| `cifar10_quick` | quick | small labeled split | Fast pipeline validation |
| `cifar10_default` | default | small training | Standard training |
| `cifar10_extended` | extended | small labeled split | Best accuracy on small set |
| `cifar10_quick_full` | quick | full labeled split | Baseline on full data |
| `cifar10_extended_full` | extended | full labeled split | Production run |
| `cifar10_test_only` | test_only | small labeled testing | Evaluate pretrained weights |

### ROC Analysis Notebook

The `notebooks/roc_analysis.ipynb` notebook compares model predictions across experiments by generating ROC curves. Configured via `src/configs/roc_analysis.py`. Takes asset RIDs (prediction CSVs) as input.

See the [full CIFAR-10 documentation](https://informatics-isi-edu.github.io/deriva-ml-model-template/reference/cifar10-example/) for additional details.
