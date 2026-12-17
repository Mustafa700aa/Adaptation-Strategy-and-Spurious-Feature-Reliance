"""Stage 4 subset assembly, validation partition verification, and uint8 crop cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .. import constants
from ..data.preprocessing import preprocess_to_uint8, preprocessing_hash
from ..storage.atomic import atomic_write_json, sha256_file


class SubsetGateError(ValueError):
    """Raised when a subset or validation-split quality gate fails."""


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SubsetGateError(f"missing manifest: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_validation_halves(repo_root: Path) -> tuple[list[str], list[str]]:
    """Return disjoint (selection_half_ids, dfr_half_ids) verified against protocol."""
    v = _load_json(Path(repo_root) / "data_manifest" / "validation_split.json")
    sel = [str(x) for x in v.get("selection_half_ids", [])]
    dfr = [str(x) for x in v.get("dfr_half_ids", [])]
    if not sel or not dfr:
        raise SubsetGateError("validation_split.json has empty halves")
    if len(set(sel)) != len(sel) or len(set(dfr)) != len(dfr):
        raise SubsetGateError("duplicate image IDs inside validation halves")
    if set(sel) & set(dfr):
        raise SubsetGateError("validation halves overlap")
    want_sel = int(constants.DATASET_LOCKED["validation_partition"]["selection_half"]["total"])
    want_dfr = int(constants.DATASET_LOCKED["validation_partition"]["dfr_half"]["total"])
    if len(sel) != want_sel or len(dfr) != want_dfr:
        raise SubsetGateError(
            f"validation half sizes {(len(sel), len(dfr))} != {(want_sel, want_dfr)}"
        )
    return sel, dfr


def load_subset_ids(
    repo_root: Path, replicate: int, level_pct: int
) -> tuple[list[str], str, str, dict[str, int]]:
    """Load paired training image IDs for (replicate, level_pct) with gate checks."""
    subsets_dir = Path(repo_root) / "data_manifest" / "subsets"
    maj_path = subsets_dir / "majority_train_ids.json"
    rep_path = subsets_dir / f"replicate_{int(replicate)}.json"

    maj = _load_json(maj_path)
    rep = _load_json(rep_path)

    maj_00 = [str(x) for x in maj["majority_group_ids"]["0,0"]]
    maj_11 = [str(x) for x in maj["majority_group_ids"]["1,1"]]
    want_maj = constants.PROTOCOL_LOCKED["majority_group_counts"]
    if len(maj_00) != want_maj["landbird_on_land"] or len(maj_11) != want_maj["waterbird_on_water"]:
        raise SubsetGateError("majority_train_ids.json counts do not match locked protocol")

    if int(rep.get("replicate", -1)) != int(replicate):
        raise SubsetGateError(f"replicate mismatch in {rep_path}")
    want_seed = constants.PROTOCOL_LOCKED["subset_seeds"][int(replicate) - 1]
    if int(rep.get("subset_seed", -1)) != want_seed:
        raise SubsetGateError(f"subset_seed mismatch in {rep_path}")

    levels_dict = rep["levels"]
    for group in ("0,1", "1,0"):
        for small, big in (("5", "10"), ("10", "25"), ("25", "100")):
            if not set(levels_dict[small][group]).issubset(levels_dict[big][group]):
                raise SubsetGateError(f"nested containment violated in replicate {replicate}")

    level_key = str(int(level_pct))
    min_01 = [str(x) for x in levels_dict[level_key]["0,1"]]
    min_10 = [str(x) for x in levels_dict[level_key]["1,0"]]
    want_min = constants.PROTOCOL_LOCKED["minority_group_levels"][int(level_pct)]
    if len(min_01) != want_min["landbird_on_water"] or len(min_10) != want_min["waterbird_on_land"]:
        raise SubsetGateError(
            f"minority counts mismatch at level {level_pct}% in replicate {replicate}"
        )

    combined = maj_00 + min_01 + min_10 + maj_11
    if len(set(combined)) != len(combined):
        raise SubsetGateError("duplicate image IDs across majority/minority subsets")

    counts = {
        "0,0": len(maj_00),
        "0,1": len(min_01),
        "1,0": len(min_10),
        "1,1": len(maj_11),
    }
    rel_manifest = f"data_manifest/subsets/replicate_{int(replicate)}.json"
    return combined, rel_manifest, sha256_file(rep_path), counts


def select_indices_by_ids(
    available_ids: list[str],
    target_ids: list[str],
    *,
    forbidden_ids: set[str] | None = None,
) -> list[int]:
    """Map target_ids -> row indices, asserting exact coverage and zero leakage."""
    id_to_idx = {str(img_id): idx for idx, img_id in enumerate(available_ids)}
    if len(id_to_idx) != len(available_ids):
        raise SubsetGateError("duplicate image IDs in source split")
    if forbidden_ids:
        leaked = set(target_ids) & forbidden_ids
        if leaked:
            raise SubsetGateError(f"forbidden/test ID leakage detected: {len(leaked)} IDs")
    missing = [i for i in target_ids if i not in id_to_idx]
    if missing:
        raise SubsetGateError(f"missing {len(missing)} requested image IDs in split")
    return [id_to_idx[str(i)] for i in target_ids]


def save_uint8_cache(
    path: Path,
    ids: list[str],
    groups: list[str],
    ys: list[int],
    aa: list[int],
    images: np.ndarray,
    metadata: dict[str, Any],
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        ids=np.array(ids),
        groups=np.array(groups),
        y=np.array(ys, dtype=np.int64),
        a=np.array(aa, dtype=np.int64),
        images=np.asarray(images, dtype=np.uint8),
    )
    meta_path = path.with_name(path.stem + ".meta.json")
    atomic_write_json(meta_path, metadata)
    return path


def load_uint8_cache(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(path)
    with np.load(path) as data:
        payload = {
            "ids": [str(x) for x in data["ids"].tolist()],
            "groups": [str(x) for x in data["groups"].tolist()],
            "y": np.asarray(data["y"], dtype=np.int64),
            "a": np.asarray(data["a"], dtype=np.int64),
            "images": np.asarray(data["images"], dtype=np.uint8),
        }
    meta_path = path.with_name(path.stem + ".meta.json")
    with meta_path.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)
    return payload, meta


def load_or_build_uint8_cache(
    data_access,
    pre_eval,
    split: str,
    cache_path: Path,
    expected_count: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load verified uint8 224x224 crops for a split, or build and cache once."""
    pre_eval.request_features(split)
    cache_path = Path(cache_path)
    meta_path = cache_path.with_name(cache_path.stem + ".meta.json")
    p_hash = preprocessing_hash()
    ds_rev = constants.DATASET_LOCKED["revision"]
    if cache_path.is_file() and meta_path.is_file():
        payload, meta = load_uint8_cache(cache_path)
        if (
            meta.get("preprocessing_hash") == p_hash
            and meta.get("dataset_revision") == ds_rev
            and meta.get("split") == split
            and len(payload["ids"]) == expected_count
            and payload["images"].shape == (expected_count, 224, 224, 3)
            and payload["images"].dtype == np.uint8
        ):
            return payload, meta

    rows = data_access.load_rows(split, purpose="uint8_tensor_cache")
    if len(rows) != expected_count:
        raise SubsetGateError(f"{split} row count {len(rows)} != expected {expected_count}")
    crops = np.stack([preprocess_to_uint8(r["image_bytes"]) for r in rows]).astype(np.uint8)
    ids = [str(r["id"]) for r in rows]
    groups = [str(r["group"]) for r in rows]
    ys = [int(r["y"]) for r in rows]
    aa = [int(r["a"]) for r in rows]
    meta = {
        "split": split,
        "count": len(ids),
        "dataset_revision": ds_rev,
        "model_revision": constants.MODEL_LOCKED["revision"],
        "preprocessing_hash": p_hash,
        "shape": list(crops.shape),
        "dtype": "uint8",
    }
    save_uint8_cache(cache_path, ids, groups, ys, aa, crops, meta)
    return {
        "ids": ids,
        "groups": groups,
        "y": np.asarray(ys, dtype=np.int64),
        "a": np.asarray(aa, dtype=np.int64),
        "images": crops,
    }, meta
