---
type: Log
title: Tacit Knowledge — deriva-ml-cifar-example
description: >
  The why behind this project's DerivaML decisions — rationale, dead ends, and
  cross-discipline consequences that the catalog records but does not explain.
  Append-only; each entry is a dated tk-… decision record.
tags: [tacit-knowledge, provenance, deriva-ml]
---

# Tacit Knowledge

This file records **tacit knowledge** — the *why*, the *intent*, and the
*background* behind decisions made about this project's models and data.

The **catalog** is the source of record for everything else: data contents,
RIDs, dataset versions, workflow URLs and checksums, executions, lineage.
Don't replicate catalog-stored facts here. Don't ask this file what's in
the catalog — query the catalog directly (resources first, tools next).
When this file *needs* to reference a catalog entity, link to it
(`deriva://catalog/{host}/{cat}/ml/...`) instead of inlining its contents.

Each entry captures a decision: what was chosen, what alternatives were
considered, what was rejected and why, and any background context a future
reader would need to evaluate whether the decision still holds.

---

<a id="tk-001"></a>
### tk-001 — Created a fresh CIFAR-10 catalog on localhost ([dataset 5MCR](https://localhost/id/3/5MCR@35A-SK1B-XRTR))
**When:** 2026-06-29T08:48:13-07:00
**By:** Carl Kesselman (carl@isi.edu)

**What:** Ran `load-cifar10 --hostname localhost --create-catalog cifar10 --num-images 10000`,
minting a new catalog (**ID 3**, schema `cifar10`, alias `cifar10`) and populating
it with 10,000 CIFAR-10 images (5,000 train / 5,000 test) plus 10,000 ground-truth
label features. The loader built the standard 12-dataset family — the labeled
`Complete` corpus is [dataset 5MCR](https://localhost/id/3/5MCR@35A-SK1B-XRTR); the
eval-ready labeled splits are [Labeled_Split 6XGW](https://localhost/id/3/6XGW@35A-SK1B-XRTR)
and the small variant [Small_Labeled_Split 77AP](https://localhost/id/3/77AP@35A-SK1B-XRTR).

**Why:** Needed a working catalog for this clone of the example — the shipped
`src/configs/datasets.py` RIDs point at a *previous* demo catalog and the connection
config ships as a `localhost`/`0` placeholder, so nothing in the example resolves
until a fresh catalog exists. `localhost` was chosen as the target (a locally running
Deriva instance) rather than a shared dev/prod host, keeping this a self-contained
local setup. **10,000 images** matches the README's worked example and is well above
the ~1,002-image floor where the "small" Toronto split would degenerate
(`SmallVariantDegenerateError`). The labeled-split family carries ground truth on
both train and test partitions — the right basis for ROC / accuracy / any evaluation,
versus the training-only plain `*_split` family.

**Consequences for downstream readers:** This catalog (host `localhost`, catalog `3`)
is now the project's working catalog. To run anything against it, `src/configs/datasets.py`
must be repointed from the old demo RIDs to the RIDs the loader just created, and the
connection config (`src/configs/deriva.py` / a `dev/` override) retargeted from the
`localhost`/`0` placeholder to catalog `3` — or `--host localhost --catalog 3` passed
on the CLI. Until that wiring lands, dataset-referencing runs fail with "dataset not
found" (README §7 — the standard first-run snag). Catalog IDs are minted at create
time; re-running `--create-catalog cifar10` would create *another* catalog and
retarget the alias, leaving catalog 3 orphaned.

**Weighed alternatives:** *(host/size/family choices were made interactively this
session; the small-split family and full-60k load were considered and set aside in
favor of the 10k labeled-split family for eval-readiness at moderate load size.)*

---

<a id="tk-002"></a>
### tk-002 — Convention — localhost deriva MCP auth must go through `/mcp`, not a manual device-code link
**When:** 2026-06-29T09:05:00-07:00
**By:** Carl Kesselman (carl@isi.edu)

**What:** Wired this repo (local-only, untracked `.mcp.json` + `enabledMcpjsonServers`)
to the `dev-localhost` MCP server at `https://localhost/mcp`, then tried to produce a
standalone browser auth link so the OAuth handshake could be done outside Claude Code's
built-in flow.

**Why it's a dead end:** The deriva auth server (`https://localhost/authn`) advertises
the device-code grant globally in its `oauth-authorization-server` metadata, but the
**`deriva-mcp` OAuth client is registered only for the authorization-code + PKCE flow**.
The device-authorization endpoint rejects `deriva-mcp` with `401 unauthorized_client`
(with or without the `resource` param), and the server exposes **no dynamic client
registration endpoint** (none advertised; `POST /authn/register` → 404), so there's no
way to mint a device-flow-capable client as a workaround. A hand-built
authorization-code link *does* log in, but its `code` redirects to
`http://localhost:8080/callback` — which only has a listener when Claude Code's own
`/mcp` flow started it, so the link alone never populates Claude Code's token store.

**Consequence for downstream readers:** To authenticate the localhost (or any deriva)
MCP server in Claude Code, drive the authorization-code + PKCE flow the client
supports — the part that also runs the port-8080 callback listener that captures and
stores the token. Two equivalent entry points: the interactive `/mcp` → `<server>` →
Authenticate panel (Claude Code terminal UI), **or** the CLI command `claude mcp login
<server>` — and when running under **Claude Desktop** (where the `/mcp` panel isn't
available), the **CLI is the path**: run `claude mcp login dev-localhost` from a
terminal in this repo. For headless/SSH or when the `https://localhost` self-signed
cert makes the auto-browser round-trip awkward, use `claude mcp login --no-browser
dev-localhost`: it prints the auth URL, you log in, then paste the redirect URL back and
the CLI stores the token. Either way, **restart the session afterward** so the
`mcp__<server>__*` tools load. Don't burn time trying to construct a manual device-code
link for `deriva-mcp` — the client can't use that grant.

Two status gotchas to read correctly: (a) `claude mcp list` / `claude mcp get` showing
`✔ Connected` means the `.mcp.json` server is *approved and reachable*, NOT
authenticated — a valid bearer token is a separate state. (b) `POST
https://localhost/mcp` returns `401` until a token is presented; that 401 is "needs
auth," not "server down." Ground truth for "am I actually authenticated" is whether
`mcp__dev-localhost__*` tools load in the session (and the probe returns 200), not the
CLI's "Connected" label.

**Weighed alternatives:** Device-code flow (rejected — `unauthorized_client`);
dynamic client registration to create a permitted client (rejected — no registration
endpoint); standalone authorization-code link (rejected — no callback listener outside
the `/mcp` flow).

---

<a id="tk-003"></a>
### tk-003 — Released all 12 catalog-3 datasets to 0.2.0 and wired configs ([dataset 77AP](https://localhost/id/3/77AP@35A-SK1B-XRTR))
**When:** 2026-06-30T09:30:00-07:00
**By:** Carl Kesselman (carl@isi.edu)
**Supported by:** [tk-001](#tk-001) (created the catalog + datasets these releases promote)

**What:** Promoted all 12 loader-created datasets from their dev labels
(`0.1.0.post1.devN`) to release **`0.2.0`** via the deriva-ml Python API
(`dataset.release(bump=VersionPart.minor, description=...)`), then wired
`src/configs/datasets.py` (all 12 `DatasetSpecConfig` entries at `0.2.0`,
`default_dataset` = `cifar10_small_labeled_split` / [77AP](https://localhost/id/3/77AP@35A-SK1B-XRTR))
and `src/configs/deriva.py` (`default_deriva` → `localhost` / catalog `3`).

**Why these choices:**
- **Released, not left on dev.** Experiment configs must pin a *released* PEP 440
  version — dev labels are mutable, so pinning one silently breaks reproducibility.
  All 12 were released (not just the eval family) so every config name in
  `datasets.py` is runnable rather than half the family being stuck on unrunnable
  dev labels; the datasets are small and local, so the cost was trivial.
- **`minor` bump (→ 0.2.0).** The dev drift being promoted was member additions
  (the loader finalizing split composition), which the versioning rules classify
  as *minor*. A `patch` bump was equally defensible (the drift was really part of
  the initial load, not a new data event) — `minor` was chosen to follow the
  stated "members added = minor" rule literally.
- **`default_dataset` = small labeled split.** Small + carries ground truth on
  both partitions (eval-ready), so the no-override default is fast for dev
  iteration and valid for ROC/accuracy — versus the training-only plain-split
  family or the full-size labeled split.

**How it was done (MCP was unavailable):** `dev-localhost` MCP was unauthenticated
this session, so the release ran through the **Python API** (`dataset.release`),
not the `deriva_ml_release_dataset` MCP tool the skills lead with. Likewise the
config lines were built by constructing `DatasetSpecConfig(rid=, version=)` directly
rather than via the MCP-only `deriva_ml_get_dataset_spec` generator. Both are valid
fallbacks; note `VersionPart` imports from `deriva_ml.dataset`.

**Consequence for downstream readers:** The example is now runnable against catalog 3
with no CLI overrides — `deriva-ml-run` resolves `default_deriva` (localhost/3) and
`default_dataset` (77AP @ 0.2.0). Any future dataset mutation flips that dataset back
to a dev label and requires a fresh `release()` + a config `version=` bump + commit
before the next run, or the execution's git hash won't match the bytes loaded.
Validation done: all 12 RIDs resolve at `0.2.0` (released), `datasets.py` imports,
and the config smoke tests pass (82 passed / 3 skipped).

---
