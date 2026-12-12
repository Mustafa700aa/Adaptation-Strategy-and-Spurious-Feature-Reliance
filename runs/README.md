# runs/

Generated run manifests and the execution ledger live here (or on Google
Drive for Colab execution). Contents are excluded from Git.

- `execution_ledger.json` — the single bookkeeping authority for all
  136 encoder-training runs and 38 LP fits, with per-run status
  (planned / queued / running / resumable / succeeded / failed) and a
  rolling backup (`execution_ledger.json.bak`).
- Per-run manifests (written from Stage 4 onward) record the exact
  dataset/model revisions, seeds, configuration hash, Git commit,
  environment, attempts, Rule-A/B selections, artifact hashes, and
  test-access state for every run.

A run is marked `succeeded` only after its result schema, required
artifacts, and SHA-256 commit markers are verified. Planned or queued
runs are never counted as completed.
