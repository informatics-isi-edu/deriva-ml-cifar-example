# CIFAR-10 on DerivaML

This is a complete, runnable example of training a CIFAR-10 CNN with
**DerivaML** — data loading, model training, hyperparameter sweeps, and ROC
analysis, all tracked for reproducibility. If you know CIFAR-10 and CNNs but
have never used DerivaML, start here: this page explains what DerivaML adds to
an ordinary training workflow and walks you through setting up and running the
example.

## DerivaML in one minute (for people who already know ML)

You already know CIFAR-10 as *"60,000 labeled 32×32 images across 10 classes,
split 50,000 train / 10,000 test."* Normally you'd keep those as a folder of
files and train on them directly. DerivaML instead keeps your data — and every
run against it — in a **catalog**, a versioned database that records where
everything came from. Five concepts cover almost everything in this doc, and
each maps onto something you already know:

| DerivaML concept | What it is, in ML terms |
|---|---|
| **Catalog** | A versioned database that holds your images, labels, and the record of every run. Think "a lab notebook and a data store fused together." |
| **Asset** | A file stored in the catalog with a checksum and an origin link — here, one per CIFAR image. |
| **Feature** | A typed annotation on a row — here, each image's ground-truth class label. |
| **Dataset** | A *named, versioned* grouping of catalog rows — e.g. "the training split, version 0.2.0." You pin a version so a run is reproducible. |
| **Execution** (of a **Workflow**) | One recorded run of some code — the loader, a training run — capturing the exact code (git commit), config, inputs, and outputs. |

**Why bother, instead of just training on a folder of PNGs?**
**Reproducibility and provenance.** Because every image is an asset, every
label a feature, every grouping a versioned dataset, and every run an
execution, you can later ask questions a folder can't answer: *Which exact
images and which version of the code produced this accuracy number? What ran
against version 0.2.0 of the training set? Where did this model weight file
come from?* DerivaML records the answers as you go. Your actual training loop
stays ordinary PyTorch — DerivaML wraps around it; it doesn't replace it.

That's the whole idea. The rest of this page is: get a catalog, load CIFAR into
it, train, and analyze — with pointers to how each piece works.

## Prerequisites

Running this example needs a **Deriva catalog** to load data into. Two options:

- **Local (recommended for trying it out):** stand up a catalog on your own
  machine with [deriva-docker](https://github.com/informatics-isi-edu/deriva-docker).
  Your hostname is then `localhost`.
- **Existing server:** if you already have access to a Deriva host, use its
  hostname.

Then authenticate once per host:

```bash
uv run deriva-globus-auth-utils login --host <hostname>
```

(Full environment setup — `uv sync`, dependency groups — is in the
[README](README.md).)

## Quick Start

The first command **creates a fresh catalog** and loads CIFAR into it; the rest
train and analyze. Replace `<hostname>` with `localhost` (deriva-docker) or your
server.

```bash
# 1. Create a catalog named "cifar10" and load 10,000 images into it.
#    (First run only. To load into an EXISTING catalog, use
#     --catalog-id <id> instead of --create-catalog.)
uv run load-cifar10 --hostname <hostname> --create-catalog cifar10 --num-images 10000 --show-urls

# 2. Train the CNN (fast 3-epoch preset, good for a first run).
uv run deriva-ml-run +experiment=cifar10_quick

# 3. Run a learning-rate sweep.
uv run deriva-ml-run +multirun=lr_sweep

# 4. Analyze results with ROC curves.
uv run deriva-ml-run-notebook notebooks/roc_analysis.ipynb
```

The load takes a few minutes (it downloads the CIFAR archive and uploads
images). `--show-urls` prints a browsable catalog URL for each dataset it
creates — open one to see your images, labels, and splits in the catalog UI.

> **Note:** After loading, the dataset RIDs (record IDs) in
> `src/configs/datasets.py` must point at *your* catalog. The loader prints the
> RIDs it created; wire them into the config before training. See
> [README §6](README.md) for the procedure — this is the most common first-run
> snag.

## The datasets the loader creates

The loader builds several **datasets** (versioned groupings) from the same
images, so you can pick the train/test split that fits your experiment:

| Dataset config | Test partition is… | Use for |
|---|---|---|
| `cifar10_small_labeled_split` | a 20% holdout of the training images | quick experiments, ROC analysis **(recommended default)** |
| `cifar10_labeled_split` | a 20% holdout of the training images | full-scale experiments, ROC analysis |
| `cifar10_split` | the official Toronto `test_batch` | results comparable to the standard CIFAR-10 benchmark |

Every dataset carries ground-truth labels on both partitions. The distinction is
only *which images* form the test set:

- **`*_labeled_split`** — the test partition is a held-out 20% of the training
  images (produced by DerivaML's `split_dataset()`). Use this for ROC analysis
  or cross-validation, when you want to keep the official `test_batch` reserved
  for a final evaluation.
- **`*_split`** — the test partition is the official Toronto `test_batch` (a
  separate 10K set). Use this when you want numbers comparable to the standard
  benchmark.

Small variants (`cifar10_small_*`) are stratified subsamples for fast
iteration — same shape, fewer images.

## Loading the data: what actually happens

`load-cifar10` turns raw CIFAR image files into that fully-tracked catalog. You
don't need to understand its internals to *use* it (the Quick Start is enough) —
but understanding the shape helps you read the catalog it produces, and it's the
part you'd adapt for your own data.

### The data's journey, end to end

A single CIFAR image passes through four stages before you can train on it. Each
stage is one `--phase` of the loader and one Python module:

```
Toronto archive (.tar.gz of pickles)
        │  Stage 1 (schema): create/connect the catalog, then declare the
        │                    "domain model" — the Image asset table, the class
        │                    vocabulary, the label feature, and the dataset/
        │                    workflow types the later stages tag things with
        ▼
raw PNG in a local cache            e.g. ~/.cache/.../cifar10_source/train/train_frog_42.png
        │  Stage 2 (register): sample a class-balanced subset, write PNGs to a
        │                      local cache, and record them in the catalog BY
        │                      REFERENCE — no image bytes uploaded yet
        ▼
File record (points at local file)   Execution 1: "CIFAR_Source_Registration"
        │  Stage 3 (upload): read those File records, upload the actual pixel
        │                    bytes as Image ASSETS, and attach each image's
        │                    ground-truth class as a label feature
        ▼
Image asset + label feature          Execution 2: "CIFAR_Image_Upload"
        │  Stage 4 (datasets): group the Image rows into the versioned datasets
        │                      above (Complete, Split, Labeled_Split, and the
        │                      small subsamples)
        ▼
Versioned datasets the model trains on
```

You normally run all four together (`--phase all`, the default). You can also
run one at a time (`--phase schema|register|upload|datasets`) to resume after a
partial failure — each stage reads what it needs back from the catalog, so they
don't depend on each other's in-memory state.

That's all a user needs. The rest of this section explains *why* the loader is
built the way it is — read on if you're curious or adapting it; skip to
[The model](#the-model) otherwise.

---

### How the loader works (for the curious / for adapting it)

Each of the four stages is a worked example of one DerivaML pattern:

| Stage (`--phase`) | Module | Pattern demonstrated |
|---|---|---|
| `schema` | [`_cifar10_schema.py`](src/scripts/_cifar10_schema.py) | Catalog + schema setup: create or connect the catalog, then declare the domain model — asset table, vocabulary, feature, and the workflow/dataset types the later stages tag with |
| `register` | [`_cifar10_register.py`](src/scripts/_cifar10_register.py) | Source-image registration: class-balanced sampling → local cache → `add_files` records the PNGs as a by-reference `File` dataset (`cifar10_source`). The loader's first execution |
| `upload` | [`_cifar10_upload.py`](src/scripts/_cifar10_upload.py) | File-dataset consumption + upload: consume the `File` dataset as an execution Input, upload the `Image` assets, attach a label feature to each. The loader's second execution |
| `datasets` | [`_cifar10_datasets.py`](src/scripts/_cifar10_datasets.py) | Dataset assembly: query the uploaded `Image` rows, partition by attribute, build the nested dataset hierarchy with derived holdout splits |

**Why register first, then upload? (the two-execution pattern).** The loader
ingests data in two executions, not one:

1. **Execution 1 (`CIFAR_Source_Registration`)** records the sampled PNGs *by
   reference* — it creates catalog `File` rows that point at the local files,
   copying no image bytes. Its output is a `File` dataset (`cifar10_source`)
   whose `train/` and `test/` children mirror the Toronto split.
2. **Execution 2 (`CIFAR_Image_Upload`)** consumes that `File` dataset as an
   **Input**, reads the referenced pixels, and uploads them as `Image`
   **assets** — this is the step that actually stores bytes — attaching a
   ground-truth label feature to each.

The reason to split it is **provenance**. Because the source `File` dataset is a
declared *Input* of the upload execution and the `Image` assets are its
*Outputs*, the catalog records a traversable edge:

```
source File dataset  ──input──▶  upload execution  ──output──▶  Image assets
```

Later, anyone (or any tool) can ask an `Image` asset "where did you come from?"
and walk back through the upload execution to the exact source files, and from
there to the code and parameters that produced them. A one-shot upload would
store the pixels but leave that lineage unrecorded — recording it is the point.

**Two implementation details worth knowing if you adapt the loader:**

- **The class is encoded in each filename** (`<partition>_<class>_<stem>.png`,
  e.g. `train_frog_42.png`). This lets the labeling step recover an image's
  class from catalog state rather than from an in-memory variable, and lets the
  `datasets` stage split train from test on the filename prefix — which is what
  keeps the stages independent and resumable.
- **By-reference inputs need `materialize=False`.** The source `File` dataset's
  rows carry local-path (`tag://`) URLs, not object-store URLs, so consuming it
  as an execution Input uses `DatasetSpec(materialize=False)`; the default
  (`True`) would try to byte-fetch those local URLs and fail.

### Adapting the loader for your own data

The four stage modules are the seams you replace. Lines marked
`# DOMAIN: replace for your data` flag the exact edit points:

1. Replace `_cifar10_source.py` — the data-source layer (downloads the archive,
   samples and writes PNGs to a cache, writes `labels.csv`) — with code that
   produces your own source files.
2. Adjust `_cifar10_schema.py` to declare your domain model: an asset table for
   your data type, vocabularies for your categories and dataset types, and a
   feature for your labels.
3. Adjust `_cifar10_register.py` to stage your files and register them as a
   by-reference `File` dataset (Execution 1).
4. Adjust `_cifar10_upload.py` to consume that `File` dataset (Execution 2) and
   upload your data, using a naming or metadata convention that lets features
   and datasets be derived from catalog state.
5. Adjust `_cifar10_datasets.py` to assemble the dataset hierarchy your
   experiments need.

The orchestrator (`load_cifar10.py`) stays a thin CLI shim — you only edit it to
update the stage imports and the summary-banner labels.

## The model

The example trains an ordinary 2-layer CNN
([`src/models/cifar10_cnn.py`](src/models/cifar10_cnn.py)) — nothing DerivaML-
specific about the network itself:

**Architecture:** Conv2d(3, C1) → ReLU → MaxPool → Conv2d(C1, C2) → ReLU →
MaxPool → Linear(C2×8×8, hidden) → ReLU → Linear(hidden, 10).

**How the data reaches the training loop:** when you run
`deriva-ml-run +experiment=...`, DerivaML downloads the pinned dataset version
as a self-contained bundle (a **BDBag** — a portable archive of the dataset's
files plus a manifest), reshapes it into the `ImageFolder` layout torchvision
expects (via `restructure_assets()`), and hands it to a normal DataLoader. Your
training loop is ordinary PyTorch; the weights and a per-image prediction CSV
are saved back to the catalog as assets of the training execution — so the run
is reproducible and its outputs are traceable.

### Model configs

Hyperparameter presets, defined in
[`src/configs/cifar10_cnn.py`](src/configs/cifar10_cnn.py):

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

### Experiment presets

An **experiment** bundles a model config with a dataset so you run it by name
(`+experiment=<name>`). Defined in
[`src/configs/experiments.py`](src/configs/experiments.py):

| Experiment | Model config | Dataset | Purpose |
|-----------|-------------|---------|---------|
| `cifar10_quick` | quick | small labeled split | Fast pipeline validation |
| `cifar10_default` | default | small training | Standard training |
| `cifar10_extended` | extended | small labeled split | Best accuracy on small set |
| `cifar10_quick_full` | quick | full labeled split | Baseline on full data |
| `cifar10_extended_full` | extended | full labeled split | Production run |
| `cifar10_test_only` | test_only | small labeled testing | Evaluate pretrained weights |

### ROC analysis notebook

[`notebooks/roc_analysis.ipynb`](notebooks/roc_analysis.ipynb) compares model
predictions across experiments by generating ROC curves. It reads the prediction
CSVs that training runs saved as assets (referenced by their catalog record IDs,
or **RIDs**) and is configured via
[`src/configs/roc_analysis.py`](src/configs/roc_analysis.py).

---

See the [full CIFAR-10 documentation](https://informatics-isi-edu.github.io/deriva-ml-model-template/reference/cifar10-example/)
for additional detail.
