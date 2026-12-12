"""Assembled run-manifest JSON schema (Phase 3 Section 11.2)."""

from __future__ import annotations

from typing import Any

from .manifest_schema_a import MANIFEST_SCHEMA_VERSION, PROPS_A, REQUIRED_FIELDS
from .manifest_schema_b import PROPS_B

RUN_MANIFEST_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "wb_adapt run manifest (Phase 3 Section 11.2)",
    "type": "object",
    "additionalProperties": False,
    "required": REQUIRED_FIELDS,
    "properties": {**PROPS_A, **PROPS_B},
}
