# release/

Protocol-freeze and release records.

`protocol_freeze.json` is generated in Stage 9 — deliberately NOT
created now. It must contain at least: schema_version, freeze_tag,
freeze_commit, clean_tree=true, ledger_complete=true,
analysis_script_sha256, config_hash, and workload_accounting
(136 encoder runs / 38 LP fits verified). It is the only artifact that
can unlock test-set evaluation, via
`ReleaseGate.verify_and_issue()`.

The freeze record is committed to Git deliberately (it is small, text,
and central to traceability). Generated artifact checksums live in
`artifact_checksums.json` (excluded from Git).
