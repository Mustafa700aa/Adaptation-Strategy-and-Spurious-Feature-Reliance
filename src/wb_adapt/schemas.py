"""Schema validation entry points (run manifest, release record)."""

from __future__ import annotations

from typing import Any

import jsonschema

from .manifest_schema import MANIFEST_SCHEMA_VERSION, RUN_MANIFEST_SCHEMA

RELEASE_RECORD_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "freeze_tag", "freeze_commit",
                 "clean_tree", "ledger_complete", "analysis_script_sha256",
                 "config_hash", "workload_accounting"],
    "properties": {
        "schema_version": {"type": "string"},
        "freeze_tag": {"type": "string", "minLength": 1},
        "freeze_commit": {"type": "string", "minLength": 1},
        "clean_tree": {"const": True},
        "ledger_complete": {"const": True},
        "analysis_script_sha256": {"type": "string",
                                   "pattern": "^[0-9a-f]{64}$"},
        "config_hash": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "workload_accounting": {
            "type": "object",
            "required": ["total_encoder_runs", "total_lp_fits"],
            "properties": {
                "total_encoder_runs": {"const": 136},
                "total_lp_fits": {"const": 38},
            },
        },
    },
}


def validate_manifest(manifest: dict) -> None:
    """Validate a run manifest against the Phase 3 Section 11.2 schema."""
    jsonschema.validate(manifest, RUN_MANIFEST_SCHEMA)


def validate_release_record(record: dict) -> None:
    """Validate a protocol-freeze release record."""
    jsonschema.validate(record, RELEASE_RECORD_SCHEMA)
