"""Commit-marker naming, generation listing, and validation."""

from __future__ import annotations

import json
from pathlib import Path

MARKER_SCHEMA_VERSION = "1.0"


class MarkerValidationError(Exception):
    """Raised when a commit marker is missing fields or fails validation."""


def marker_path(marker_root: str | Path, artifact_id: str, generation: int) -> Path:
    return Path(marker_root) / f"{artifact_id}.gen{generation:06d}.json"


def payload_path(payload_root: str | Path, artifact_id: str, sha256: str) -> Path:
    return Path(payload_root) / f"{artifact_id}.{sha256[:16]}.bin"


def list_generations(marker_root: str | Path, artifact_id: str) -> list[int]:
    """All valid generation numbers recorded for an artifact (sorted)."""
    root = Path(marker_root)
    gens: list[int] = []
    if not root.is_dir():
        return gens
    for p in root.glob(f"{artifact_id}.gen*.json"):
        try:
            gens.append(int(p.stem.split("gen")[1]))
        except (ValueError, IndexError):
            continue
    return sorted(gens)


def validate_marker(marker: object) -> None:
    """Validate a commit marker object; raise MarkerValidationError otherwise."""
    if not isinstance(marker, dict):
        raise MarkerValidationError("marker must be a JSON object")
    if marker.get("marker_schema_version") != MARKER_SCHEMA_VERSION:
        raise MarkerValidationError(
            f"marker schema version mismatch: {marker.get('marker_schema_version')!r}"
        )
    for key in ("artifact_id", "generation", "sha256", "size_bytes",
                "payload_verified", "final_path", "artifact_type"):
        if key not in marker:
            raise MarkerValidationError(f"marker missing key: {key}")
    if not isinstance(marker["generation"], int) or marker["generation"] < 1:
        raise MarkerValidationError("marker generation must be a positive integer")
    if not isinstance(marker["size_bytes"], int) or marker["size_bytes"] < 0:
        raise MarkerValidationError("marker size_bytes must be a non-negative integer")
    if marker.get("payload_verified") is not True:
        raise MarkerValidationError("marker not marked payload_verified")
    if not isinstance(marker["final_path"], str) or not marker["final_path"]:
        raise MarkerValidationError("marker final_path must be a non-empty string")


def load_marker(path: str | Path) -> dict:
    """Load and validate a marker file; raise MarkerValidationError on any defect."""
    path = Path(path)
    if not path.is_file():
        raise MarkerValidationError(f"missing marker: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            marker = json.load(fh)
    except json.JSONDecodeError as exc:
        raise MarkerValidationError(f"corrupt marker {path}: {exc}") from exc
    validate_marker(marker)
    return marker
