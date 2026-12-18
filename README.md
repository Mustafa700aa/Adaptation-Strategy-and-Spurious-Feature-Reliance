# Adaptation Under Minority-Group Reduction

Reproducible implementation of the research project:

> **Adaptation Under Minority-Group Reduction: A Controlled Study of
> Representation Recoverability and Classifier Robustness in CLIP ViT-B/16**

* **Benchmark:** Waterbirds (pinned Hugging Face parquet conversion
  `grodino/waterbirds`, revision `e9856c710d0da2e4029d116cdd9d5fce7cc2bc80`).
* **Backbone:** OpenAI CLIP ViT-B/16 image encoder
  (`openai/clip-vit-base-patch16`, revision `2182e92bc6c938baab784752302f13a1832b5c70`).
* **Adaptation arms:** Linear Probe; LoRA rank 4, 16, 64 (q_proj/k_proj,
  alpha = rank); Full Fine-Tuning.
* **Scarcity levels:** 100%, 25%, 10%, 5% of both minority training groups
  (majority groups fixed), five paired replicates.

## Authoritative specifications

The finalized research documents are the authoritative scientific protocol:

1. `Phase_1_Literature_Review_Final_v1.1.docx`
2. `Phase_2_Research_Direction_Final_v1.1.docx`
3. `Phase_3_Final_Experimental_Design_v1.1.docx`

No implementation decision may silently change the locked scope, seeds, arms,
levels, metrics, hypotheses, or statistical procedures. Any conflict between
the code and these documents is raised as a **protocol deviation** and requires
explicit approval plus a dated protocol note.

## Repository layout

```
README.md               This file
pyproject.toml          Package definition (wb-adapt CLI, src layout)
colab_runner.ipynb      Thin Colab execution driver (no research logic)
environment/            Pinned local and Colab dependency specifications
configs/                Locked protocol, dataset, model, training, arm configs
data_manifest/          Expected dataset identity, hashes, split counts
src/wb_adapt/           Research implementation package
tests/                  Unit and integration tests (pytest)
runs/                   Run manifests and the execution ledger (generated)
predictions/            Saved predictions per selected checkpoint (generated)
analysis/               Contrast/bootstrap definitions; generated tables/figures
release/                Protocol-freeze and release records
```

Generated artifacts (checkpoints, features, predictions, result JSONs) are
persisted to **Google Drive** through a verified staging/commit-marker
protocol and are never committed to Git.

## Local setup (CPU validation only)

Local CPU validation covers configuration, integrity logic, ledger,
storage safety, DFR/s-DFR logic, metrics, and statistical code on synthetic
data. **No CLIP fine-tuning is performed locally.**

```bash
python -m venv "%USERPROFILE%\.wb_adapt\venv"
%USERPROFILE%\.wb_adapt\venv\Scripts\python -m pip install -e ".[dev]"
%USERPROFILE%\.wb_adapt\venv\Scripts\python -m pytest
```

## Colab execution

Open `colab_runner.ipynb` in Google Colab, mount Google Drive, and follow the
cells. The notebook only prepares the environment and invokes `wb-adapt`
commands; all research logic lives in this package. Official runs require a
clean source tree at a recorded commit.

## CLI overview

```
wb-adapt env verify --profile local|colab
wb-adapt config validate
wb-adapt config materialize
wb-adapt status
wb-adapt storage self-test
wb-adapt data download / verify / create-validation-split / create-subsets / verify-subsets
wb-adapt pilot --dry-run
wb-adapt pilot --profile colab
wb-adapt training self-test --profile colab
wb-adapt tune --dry-run --profile colab
wb-adapt tune --profile colab
wb-adapt core --dry-run --profile colab
wb-adapt core --profile colab
wb-adapt diagnostics --dry-run --profile colab
wb-adapt diagnostics --profile colab
wb-adapt sensitivity --dry-run --profile colab
wb-adapt sensitivity --profile colab
wb-adapt release --profile colab
wb-adapt test --profile colab
wb-adapt analysis --profile colab
```

Stage-specific commands (`data`, `pilot`, `tune`, `core`, `diagnostics`,
`sensitivity`, `release`, `test`, `analysis`) are registered and become
available in their implementation stage.

## Run accounting (fixed)

| Block               | Encoder runs | LP fits |
|---------------------|-------------:|--------:|
| Core grid           |           80 |      20 |
| Class-weighted sensitivity |     40 |      10 |
| Learning-rate tuning |          16 |       8 |
| **Total**           |          **136** | **38** |

Planned or queued runs are never counted as completed. A run is marked
`succeeded` only after its result schema, artifacts, and SHA-256 commit
markers have been verified.

## Test-set isolation

Before protocol freeze, the data-access architecture refuses test images and
labels: training, tuning, checkpoint selection, DFR, and s-DFR can only access
train/validation through pre-freeze access objects. The only permitted
pre-freeze test operation is integrity-only SHA-256 streaming of the pinned
parquet bytes (no parsing, no decoding). Every denied access is logged.
Test evaluation requires a verified release record and the protocol-freeze
tag.

## Drive artifact safety

Active training uses Colab local storage. Artifacts are persisted to Drive
via: local atomic write -> SHA-256 -> staged copy -> staged verification ->
immutable final payload -> final verification -> commit marker -> marker
read-back validation. Readers ignore any payload without a valid commit
marker. Drive FUSE atomicity is never assumed.

## Stage status

| Stage | Contents | Status |
|-------|----------|--------|
| 1 | Foundation: repo, config system, ledger, storage, sealed test, CLI | Complete (5d9e11c) |
| 2 | Dataset integrity, validation split, nested subsets | Complete |
| 3 | Frozen-CLIP pilot, DFR/s-DFR, ceiling-risk rule | Complete (Colab T4 pilot verified; ceiling rule not triggered at 88.41% DFR-WGA) |
| 4 | Training engine, checkpoints, resume validation | Complete (Colab T4 resume equivalence verified) |
| 5 | Learning-rate tuning and freeze | Implemented; Colab execution in progress |
| 6 | Core grid (80 runs + 20 LP fits) | Implemented (`wb-adapt core`) |
| 7 | DFR/s-DFR diagnostics, drift | Implemented (`wb-adapt diagnostics`) |
| 8 | Class-weighted sensitivity (40 + 10) | Implemented (`wb-adapt sensitivity`) |
| 9 | Protocol freeze, test evaluation, analysis, reporting | Implemented (`release`, `test`, `analysis`) |
