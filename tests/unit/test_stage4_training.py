"""Unit tests for Stage 4 training engine, checkpoints, gates, and LP runs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wb_adapt.config import load_configs
from wb_adapt.features.cache import save_features
from wb_adapt.storage.artifacts import ArtifactStore
from wb_adapt.storage.execution_ledger import ExecutionLedger
from wb_adapt.storage.ledger import STATUS_SUCCEEDED
from wb_adapt.training.checkpointing import CheckpointTracker
from wb_adapt.training.engine import (
    create_warmup_cosine_lambda,
    execute_lp_run,
    run_training_selftest,
)
from wb_adapt.training.linear_probe import compute_class_weights, fit_linear_probe, head_sha256
from wb_adapt.training.models import (
    ModelGateError,
    init_shared_head_arrays,
    is_weight_decay_excluded,
    load_trainable_state_dict,
    trainable_state_dict,
    verify_arm_model_gates,
)
from wb_adapt.training.subset_loader import (
    SubsetGateError,
    load_subset_ids,
    load_validation_halves,
    select_indices_by_ids,
)
from wb_adapt.workload import materialize_all_runs


def test_compute_class_weights_formula():
    ys = [0] * 30 + [1] * 10
    cw = compute_class_weights(ys)
    assert cw["0"] == pytest.approx(40.0 / (2.0 * 30.0))
    assert cw["1"] == pytest.approx(40.0 / (2.0 * 10.0))


def test_shared_head_matches_lp_hash():
    W_s, b_s, sha_s = init_shared_head_arrays(2701, in_features=8, num_classes=2)
    assert head_sha256(W_s, b_s) == sha_s
    rng = np.random.Generator(np.random.PCG64(7))
    X = rng.normal(0.0, 0.2, size=(40, 8))
    y = np.array([0] * 20 + [1] * 20)
    groups = ["0,0"] * 10 + ["0,1"] * 10 + ["1,0"] * 10 + ["1,1"] * 10
    res = fit_linear_probe(
        X, y, X, y, groups, lr=1e-3, seed=2701, epochs=4,
        class_weights=compute_class_weights(y), provisional_lr=False,
    )
    assert res["initial_head_sha256"] == sha_s
    assert res["provisional_lr"] is False
    assert res["final_window_size"] == 8  # 40 = 32 + 8


def test_weight_decay_exclusions():
    class LayerNorm:
        pass

    assert is_weight_decay_excluded("head.bias") is True
    assert is_weight_decay_excluded("vision_model.layernorm.weight", LayerNorm()) is True
    assert is_weight_decay_excluded("vision_model.encoder.layers.0.layer_norm1.weight") is True
    assert is_weight_decay_excluded("head.weight") is False
    assert is_weight_decay_excluded("vision_model.encoder.layers.0.self_attn.q_proj.lora_A.weight") is False


def test_checkpoint_tracker_dedup_earliest_tie_and_cleanup(tmp_path):
    tracker = CheckpointTracker(tmp_path / "ckpts")
    tracker.update(1, {"tdwa": 0.80, "wga": 0.50}, lambda p: p.write_bytes(b"e1"))
    assert tracker.shared_checkpoint is True
    assert tracker.rule_a_path.name == "best_shared_ep01.pt"

    # Tie does NOT advance epoch (earliest epoch preserved).
    tracker.update(2, {"tdwa": 0.80, "wga": 0.50}, lambda p: p.write_bytes(b"e2"))
    assert tracker.rule_a_epoch == 1 and tracker.rule_b_epoch == 1

    # Rule B improves alone -> diverges while preserving ep01 for Rule A.
    tracker.update(3, {"tdwa": 0.79, "wga": 0.65}, lambda p: p.write_bytes(b"e3"))
    assert tracker.shared_checkpoint is False
    assert tracker.rule_a_epoch == 1 and tracker.rule_b_epoch == 3
    assert tracker.rule_a_path.is_file() and tracker.rule_b_path.is_file()

    # Both improve at epoch 4 -> merges into single shared file and deletes stale files.
    tracker.update(4, {"tdwa": 0.90, "wga": 0.70}, lambda p: p.write_bytes(b"e4"))
    assert tracker.shared_checkpoint is True
    assert sorted(p.name for p in (tmp_path / "ckpts").glob("best_*")) == ["best_shared_ep04.pt"]

    restored = CheckpointTracker.from_state(tmp_path / "ckpts", tracker.to_state())
    assert restored.rule_a_epoch == 4 and restored.shared_checkpoint is True


def test_subset_loader_and_leakage_gate(repo_root):
    ids_5, rel_5, sha_5, counts_5 = load_subset_ids(repo_root, replicate=1, level_pct=5)
    assert len(ids_5) == 4567
    assert counts_5 == {"0,0": 3498, "0,1": 9, "1,0": 3, "1,1": 1057}
    assert rel_5 == "data_manifest/subsets/replicate_1.json"
    assert len(sha_5) == 64

    sel_ids, dfr_ids = load_validation_halves(repo_root)
    assert len(sel_ids) == 601 and len(dfr_ids) == 598

    with pytest.raises(SubsetGateError, match="leakage"):
        select_indices_by_ids(sel_ids + dfr_ids, sel_ids, forbidden_ids={sel_ids[0]})


def _fake_param(requires_grad: bool, numel: int = 4):
    return SimpleNamespace(requires_grad=requires_grad, numel=lambda: numel)


class _FakeLoraModel:
    def __init__(self, *, blocks=12, rank=16, alpha=16, use_rslora=False,
                 text_grad=False, proj_grad=False):
        params = [
            ("head.weight", _fake_param(True, 1024)),
            ("head.bias", _fake_param(True, 2)),
            ("clip_model.text_model.encoder.layers.0.self_attn.q_proj.weight", _fake_param(text_grad)),
            ("clip_model.visual_projection.weight", _fake_param(proj_grad)),
        ]
        for b in range(blocks):
            for proj in ("q_proj", "k_proj"):
                params.append((f"clip_model.vision_model.base_model.model.encoder.layers.{b}.self_attn.{proj}.weight", _fake_param(False)))
                params.append((f"clip_model.vision_model.base_model.model.encoder.layers.{b}.self_attn.{proj}.lora_A.default.weight", _fake_param(True, rank * 4)))
                params.append((f"clip_model.vision_model.base_model.model.encoder.layers.{b}.self_attn.{proj}.lora_B.default.weight", _fake_param(True, rank * 4)))
        self._params = params
        peft_cfg = SimpleNamespace(
            r=rank, lora_alpha=alpha, use_rslora=use_rslora, target_modules={"q_proj", "k_proj"}
        )
        self.clip_model = SimpleNamespace(
            vision_model=SimpleNamespace(peft_config={"default": peft_cfg})
        )

    def named_parameters(self):
        return self._params


def test_verify_arm_model_gates_enforces_lora_and_freeze_rules():
    total = verify_arm_model_gates(_FakeLoraModel(), "lora_16")
    assert total > 1024

    with pytest.raises(ModelGateError, match="text tower"):
        verify_arm_model_gates(_FakeLoraModel(text_grad=True), "lora_16")

    with pytest.raises(ModelGateError, match="visual_projection"):
        verify_arm_model_gates(_FakeLoraModel(proj_grad=True), "lora_16")

    with pytest.raises(ModelGateError, match="missing LoRA"):
        verify_arm_model_gates(_FakeLoraModel(blocks=11), "lora_16")

    with pytest.raises(ModelGateError, match="use_rslora"):
        verify_arm_model_gates(_FakeLoraModel(use_rslora=True), "lora_16")

    with pytest.raises(ModelGateError, match="rank/alpha"):
        verify_arm_model_gates(_FakeLoraModel(rank=16, alpha=32), "lora_16")


def test_execute_lp_run_end_to_end_updates_ledger_and_commits(tmp_path, repo_root):
    syn_repo = tmp_path / "repo"
    shutil.copytree(
        repo_root, syn_repo,
        ignore=shutil.ignore_patterns("runs", "artifacts_local", ".git", "__pycache__"),
    )
    work_root = tmp_path / "work"
    art_root = tmp_path / "artifacts"
    ledger_path = syn_repo / "runs" / "execution_ledger.json"
    paths_yaml = (
        'schema_version: "1.0"\n'
        "profile: local\n"
        f"work_root: {work_root.as_posix()}\n"
        f"artifact_root: {art_root.as_posix()}\n"
        f"dataset_cache: {(tmp_path / 'cache').as_posix()}\n"
        f"ledger_path: {ledger_path.as_posix()}\n"
        "artifact_subdirs:\n"
        "  data: data\n  features: features\n  checkpoints: checkpoints\n"
        "  runs: runs\n  predictions: predictions\n  diagnostics: diagnostics\n"
        "  logs: logs\n  analysis: analysis\n  release: release\n"
    )
    (syn_repo / "configs" / "paths.local.yaml").write_text(paths_yaml, encoding="utf-8")
    cfg = load_configs(syn_repo, "local")
    defs = materialize_all_runs(cfg.protocol)
    ledger = ExecutionLedger.create(ledger_path, defs)
    lp_def = next(
        d for d in defs
        if d.block == "sensitivity" and d.arm == "lp" and d.level_pct == 5 and d.replicate == 1
    )

    # Build cached features matching real train/validation IDs in data_manifest/.
    maj = json.loads((syn_repo / "data_manifest" / "subsets" / "majority_train_ids.json").read_text())
    rep1 = json.loads((syn_repo / "data_manifest" / "subsets" / "replicate_1.json").read_text())
    train_ids, train_groups, train_y, train_a = [], [], [], []
    for g in ("0,0", "1,1"):
        for iid in maj["majority_group_ids"][g]:
            y, a = (int(x) for x in g.split(","))
            train_ids.append(iid); train_groups.append(g); train_y.append(y); train_a.append(a)
    for g in ("0,1", "1,0"):
        for iid in rep1["levels"]["100"][g]:
            y, a = (int(x) for x in g.split(","))
            train_ids.append(iid); train_groups.append(g); train_y.append(y); train_a.append(a)

    rng = np.random.Generator(np.random.PCG64(42))
    train_feats = rng.normal(0.0, 0.1, size=(len(train_ids), 512)).astype(np.float32)
    train_feats[:, 0] += np.array(train_y, dtype=np.float32) * 2.0

    val_split = json.loads((syn_repo / "data_manifest" / "validation_split.json").read_text())
    val_ids = val_split["selection_half_ids"] + val_split["dfr_half_ids"]
    val_groups = ["0,0"] * 467 + ["0,1"] * 466 + ["1,0"] * 133 + ["1,1"] * 133
    val_y = [int(g.split(",")[0]) for g in val_groups]
    val_a = [int(g.split(",")[1]) for g in val_groups]
    val_feats = rng.normal(0.0, 0.1, size=(len(val_ids), 512)).astype(np.float32)
    val_feats[:, 0] += np.array(val_y, dtype=np.float32) * 2.0

    tr_path = save_features(work_root / "train.npz", train_ids, train_groups, train_y, train_a, train_feats, {})
    va_path = save_features(work_root / "val.npz", val_ids, val_groups, val_y, val_a, val_feats, {})

    out = execute_lp_run(
        repo_root=syn_repo,
        cfg=cfg,
        defn=lp_def,
        learning_rate=1e-3,
        train_features_path=tr_path,
        val_features_path=va_path,
        ledger=ledger,
        provisional_lr=False,
    )
    assert out["manifest"]["status"] == "succeeded"
    assert out["manifest"]["training"]["loss"] == "class_weighted_cross_entropy"
    assert ledger.get(lp_def.run_id).status == STATUS_SUCCEEDED
    store = ArtifactStore(work_root, art_root)
    _, marker = store.read_committed(f"{lp_def.run_id}__manifest")
    assert marker["artifact_type"] == "manifest"


def test_training_selftest_passes_locally(repo_root, cfg):
    report = run_training_selftest(repo_root, cfg)
    assert report["pass"] is True
    assert report["training_selftest"]["checkpoint_dedup_and_cleanup"] is True
    assert report["training_selftest"]["manifest_schema_valid"] is True


def test_trainable_state_dict_excludes_frozen_params():
    class TensorLike:
        def __init__(self, val, requires_grad):
            self.val = val
            self.requires_grad = requires_grad

        def detach(self):
            return self

        def cpu(self):
            return self

        def clone(self):
            return self.val

    class FakeModel:
        def __init__(self):
            self.loaded = None

        def named_parameters(self):
            return [
                ("head.weight", TensorLike("w_head", True)),
                ("clip_model.text_model.weight", TensorLike("w_text", False)),
                ("clip_model.vision_model.lora_A.weight", TensorLike("w_lora", True)),
            ]

        def load_state_dict(self, sd, strict=True):
            self.loaded = (sd, strict)

    m = FakeModel()
    sd = trainable_state_dict(m)
    assert sd == {"head.weight": "w_head", "clip_model.vision_model.lora_A.weight": "w_lora"}
    load_trainable_state_dict(m, sd)
    assert m.loaded == (sd, False)


def test_restore_rng_states_coerces_byte_tensors(monkeypatch):
    import sys
    from wb_adapt.training.checkpointing import restore_rng_states

    calls = {}

    class FakeTensor:
        def __init__(self, tag):
            self.tag = tag

        def detach(self):
            return self

        def to(self, *, device=None, dtype=None):
            return (self.tag, device, dtype)

    class FakeGen:
        def set_state(self, val):
            calls["loader"] = val

    fake_torch = SimpleNamespace(
        uint8="uint8",
        set_rng_state=lambda s: calls.__setitem__("cpu", s),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            set_rng_state_all=lambda s: calls.__setitem__("cuda", s),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    restore_rng_states(
        {
            "python": None,
            "numpy": None,
            "torch_cpu": FakeTensor("cpu"),
            "torch_cuda": [FakeTensor("cuda0")],
            "loader_generator": FakeTensor("gen"),
        },
        loader_generator=FakeGen(),
    )
    assert calls["cpu"] == ("cpu", "cpu", "uint8")
    assert calls["cuda"] == [("cuda0", "cpu", "uint8")]
    assert calls["loader"] == ("gen", "cpu", "uint8")
