"""Verified staging / commit-marker artifact persistence.

Active training writes to LOCAL storage. Persistence to Drive follows:
verify local payload -> stage -> verify staged -> immutable final path ->
verify final -> atomic commit marker -> read-back validation. Readers
ignore any payload without a valid commit marker. Re-committing
identical content is idempotent; changed content for the same
artifact_id creates a new immutable generation (never overwritten).
"""

from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path
from typing import Callable

from .atomic import atomic_write_json, sha256_file
from .markers import (
    MarkerValidationError,
    list_generations,
    load_marker,
    marker_path,
    payload_path,
    validate_marker,
)


class InsufficientStorageError(Exception):
    """Raised before any transfer when free space is below the required budget."""


class ArtifactVerificationError(Exception):
    """Raised when a staged/final payload or commit marker fails verification."""


def _default_transfer(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def verify_payload(path: Path, size: int, sha: str) -> None:
    if not path.is_file():
        raise ArtifactVerificationError(f"payload missing: {path}")
    if path.stat().st_size != size:
        raise ArtifactVerificationError(f"size mismatch at {path}: {path.stat().st_size} != {size}")
    actual_sha = sha256_file(path)
    if actual_sha != sha:
        raise ArtifactVerificationError(f"sha256 mismatch at {path}: {actual_sha} != {sha}")


class ArtifactStore:
    """Staging/commit-marker persistence over work + persistent roots."""

    def __init__(
        self,
        work_root: str | Path,
        persistent_root: str | Path,
        *,
        transfer: Callable[[Path, Path], None] = _default_transfer,
        free_space_of: Callable[[Path], int] | None = None,
        safety_margin_bytes: int = 64 * 1024 * 1024,
    ):
        self.work_root = Path(work_root)
        self.persistent_root = Path(persistent_root)
        self.staging_root = self.persistent_root / "staging"
        self.payload_root = self.persistent_root / "artifacts"
        self.marker_root = self.persistent_root / "markers"
        self._transfer = transfer
        self._free_space_of = free_space_of
        self.safety_margin_bytes = safety_margin_bytes

    def _require_space(self, needed: int) -> None:
        if self._free_space_of is None:
            return
        free = self._free_space_of(self.persistent_root)
        if free < needed + self.safety_margin_bytes:
            raise InsufficientStorageError(
                f"insufficient persistent storage: free={free}, "
                f"needed={needed}+margin={self.safety_margin_bytes}"
            )

    def commit_payload(
        self,
        local_path: str | Path,
        artifact_id: str,
        *,
        artifact_type: str,
        run_id: str | None = None,
        config_sha256: str | None = None,
        epoch: int | None = None,
        metadata: dict | None = None,
    ) -> dict:
        """Persist a local payload; return its verified commit marker."""
        local = Path(local_path)
        size = local.stat().st_size
        sha = sha256_file(local)

        # Idempotent re-commit of identical content: reuse the existing marker.
        for gen in reversed(list_generations(self.marker_root, artifact_id)):
            try:
                _, marker = self.read_committed(artifact_id, generation=gen)
            except (ArtifactVerificationError, MarkerValidationError):
                continue
            if marker["sha256"] == sha and marker["size_bytes"] == size:
                return marker

        self._require_space(size)
        staged = self.staging_root / f"{artifact_id}.{uuid.uuid4().hex}.staging"
        self._transfer(local, staged)
        verify_payload(staged, size, sha)

        final = payload_path(self.payload_root, artifact_id, sha)
        if final.is_file():
            verify_payload(final, size, sha)
        else:
            self._transfer(staged, final)
            verify_payload(final, size, sha)

        generation = len(list_generations(self.marker_root, artifact_id)) + 1
        marker = {
            "marker_schema_version": "1.0",
            "artifact_id": artifact_id,
            "artifact_type": artifact_type,
            "run_id": run_id,
            "config_sha256": config_sha256,
            "epoch": epoch,
            "generation": generation,
            "sha256": sha,
            "size_bytes": size,
            "source_path": str(local),
            "final_path": str(final),
            "metadata": metadata or {},
            "payload_verified": True,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        validate_marker(marker)
        m_path = marker_path(self.marker_root, artifact_id, generation)
        atomic_write_json(m_path, marker)
        if load_marker(m_path) != marker:
            raise ArtifactVerificationError("commit marker read-back mismatch")
        try:
            staged.unlink()
        except OSError:
            pass
        return marker

    def read_committed(
        self, artifact_id: str, *, generation: int | None = None
    ) -> tuple[Path, dict]:
        """Return (payload_path, marker) only for a fully verified artifact."""
        gens = list_generations(self.marker_root, artifact_id)
        if not gens:
            raise ArtifactVerificationError(f"no commit marker for {artifact_id!r}")
        gen = generation if generation is not None else gens[-1]
        marker = load_marker(marker_path(self.marker_root, artifact_id, gen))
        payload = Path(marker["final_path"])
        verify_payload(payload, int(marker["size_bytes"]), marker["sha256"])
        return payload, marker
