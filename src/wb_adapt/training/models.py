"""Stage 4 arm model builders, shared head initialization, and quality gates.

Supports all trainable encoder arms (lora_4, lora_16, lora_64, full_ft) using
the pinned CLIP ViT-B/16 backbone. Torch/PEFT imports are lazy so the module
remains importable in the CPU validation environment.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .. import constants


class ModelGateError(RuntimeError):
    """Raised when an arm's trainable/frozen/LoRA structure violates the protocol."""


def init_shared_head_arrays(seed: int, in_features: int = 512, num_classes: int = 2) -> tuple[np.ndarray, np.ndarray, str]:
    """Deterministically generate shared initial head (W, b) and its SHA-256."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    W = rng.normal(0.0, 0.02, size=(in_features, num_classes)).astype(np.float64)
    b = np.zeros(num_classes, dtype=np.float64)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(W, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(b, dtype=np.float64).tobytes())
    return W, b, h.hexdigest()


def is_weight_decay_excluded(param_name: str, module: Any = None) -> bool:
    """Return True for biases and normalization parameters (Phase 3 Section 5)."""
    if param_name == "bias" or param_name.endswith(".bias"):
        return True
    lower = param_name.lower()
    if any(tok in lower for tok in ("layernorm", "layer_norm", "batchnorm", "groupnorm", ".norm", "ln_")):
        return True
    if module is not None:
        cls_name = type(module).__name__.lower()
        if "norm" in cls_name:
            return True
    return False


def build_param_groups(
    model: Any,
    *,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups separating head/backbone LRs and decay exclusions."""
    module_by_param: dict[int, Any] = {}
    for mod in model.modules():
        for p in mod.parameters(recurse=False):
            module_by_param[id(p)] = mod

    buckets: dict[tuple[float, float], list[Any]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr = float(head_lr) if name.startswith("head.") else float(backbone_lr)
        wd = 0.0 if is_weight_decay_excluded(name, module_by_param.get(id(param))) else float(weight_decay)
        buckets.setdefault((lr, wd), []).append(param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in sorted(buckets.items())
    ]


def _freeze_all(module: Any) -> None:
    for p in module.parameters():
        p.requires_grad = False


def build_arm_model(
    arm: str,
    *,
    head_seed: int,
    base_clip_model: Any | None = None,
    gradient_checkpointing: bool = False,
    local_files_only: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Construct an adapted CLIP classifier for ``arm`` and verify all gates."""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError(
            "torch is required to build encoder training models; run on Colab GPU"
        ) from exc

    if arm not in constants.PROTOCOL_LOCKED["trainable_arms"]:
        raise ValueError(f"arm {arm!r} is not an encoder-training arm")

    if base_clip_model is None:
        from ..models.clip import load_pinned_clip
        clip_model, _ = load_pinned_clip(local_files_only=local_files_only)
    else:
        clip_model = base_clip_model

    _freeze_all(clip_model)

    lora_meta: dict[str, Any] | None = None
    if arm.startswith("lora_"):
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise RuntimeError("peft is required for LoRA arms; run on Colab GPU") from exc
        rank = int(arm.removeprefix("lora_"))
        lora_cfg = LoraConfig(
            r=rank,
            lora_alpha=rank,
            lora_dropout=float(constants.MODEL_LOCKED["lora"]["dropout"]),
            use_rslora=bool(constants.MODEL_LOCKED["lora"]["use_rslora"]),
            target_modules=list(constants.MODEL_LOCKED["lora"]["target_modules"]),
            bias="none",
        )
        # Apply LoRA strictly to vision_model so text_model remains untouched/frozen.
        clip_model.vision_model = get_peft_model(clip_model.vision_model, lora_cfg)
        lora_meta = {
            "rank": rank,
            "alpha": rank,
            "dropout": float(constants.MODEL_LOCKED["lora"]["dropout"]),
            "use_rslora": False,
            "target_modules": list(constants.MODEL_LOCKED["lora"]["target_modules"]),
            "vision_blocks_adapted": int(constants.MODEL_LOCKED["num_vision_blocks"]),
        }
    elif arm == "full_ft":
        for p in clip_model.vision_model.parameters():
            p.requires_grad = True
        if hasattr(clip_model, "visual_projection"):
            for p in clip_model.visual_projection.parameters():
                p.requires_grad = True
        if gradient_checkpointing and hasattr(clip_model.vision_model, "gradient_checkpointing_enable"):
            clip_model.vision_model.gradient_checkpointing_enable()

    feature_dim = int(constants.MODEL_LOCKED["feature_dim"])
    num_classes = int(constants.MODEL_LOCKED["classifier"]["num_classes"])
    W, b, init_head_sha = init_shared_head_arrays(head_seed, feature_dim, num_classes)
    head = nn.Linear(feature_dim, num_classes)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(W.T.astype(np.float32)))
        head.bias.copy_(torch.from_numpy(b.astype(np.float32)))

    class AdaptedCLIPClassifier(nn.Module):
        def __init__(self, backbone: Any, cls_head: nn.Linear):
            super().__init__()
            self.clip_model = backbone
            self.head = cls_head

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            emb = self.clip_model.get_image_features(pixel_values=pixel_values)
            if hasattr(emb, "pooler_output"):
                emb = emb.pooler_output
            emb = F.normalize(emb, dim=-1)
            return self.head(emb)

    model = AdaptedCLIPClassifier(clip_model, head)
    trainable_count = verify_arm_model_gates(model, arm)
    info = {
        "arm": arm,
        "trainable_parameter_count": trainable_count,
        "initial_head_sha256": init_head_sha,
        "lora": lora_meta,
    }
    return model, info


def verify_arm_model_gates(model: Any, arm: str) -> int:
    """Enforce Phase 3 Section 11.3 parameter-policy and LoRA-module gates."""
    named = list(model.named_parameters())
    trainable = [(n, p) for n, p in named if p.requires_grad]
    if not trainable:
        raise ModelGateError(f"arm {arm}: no trainable parameters")

    # Text tower must always be completely frozen.
    text_trainable = [
        n for n, _ in trainable
        if ".text_model." in n or ".text_projection." in n or n.endswith("logit_scale")
    ]
    if text_trainable:
        raise ModelGateError(f"arm {arm}: text tower parameters are trainable: {text_trainable[:5]}")

    head_trainable = [n for n, _ in trainable if n.startswith("head.")]
    if len(head_trainable) != 2:
        raise ModelGateError(f"arm {arm}: expected 2 trainable head tensors, got {head_trainable}")

    if arm.startswith("lora_"):
        rank = int(arm.removeprefix("lora_"))
        proj_trainable = [n for n, _ in trainable if ".visual_projection." in n]
        if proj_trainable:
            raise ModelGateError(f"arm {arm}: visual_projection must be frozen for LoRA")
        non_lora_backbone = [
            n for n, _ in trainable
            if not n.startswith("head.") and "lora_" not in n
        ]
        if non_lora_backbone:
            raise ModelGateError(
                f"arm {arm}: non-LoRA backbone weights are trainable: {non_lora_backbone[:5]}"
            )
        n_blocks = int(constants.MODEL_LOCKED["num_vision_blocks"])
        for blk in range(n_blocks):
            for proj in constants.MODEL_LOCKED["lora"]["target_modules"]:
                hits = [
                    n for n, _ in trainable
                    if f".layers.{blk}.self_attn.{proj}." in n and "lora_" in n
                ]
                if len(hits) != 2:
                    raise ModelGateError(
                        f"arm {arm}: missing LoRA A/B tensors in vision block {blk} {proj}: {hits}"
                    )
        peft_cfgs = getattr(model.clip_model.vision_model, "peft_config", None)
        if not peft_cfgs:
            raise ModelGateError(f"arm {arm}: missing peft_config on vision_model")
        for cfg in peft_cfgs.values():
            if int(cfg.r) != rank or int(cfg.lora_alpha) != rank:
                raise ModelGateError(
                    f"arm {arm}: LoRA rank/alpha mismatch (r={cfg.r}, alpha={cfg.lora_alpha})"
                )
            if bool(cfg.use_rslora):
                raise ModelGateError(f"arm {arm}: use_rslora must be False")
            if set(cfg.target_modules) != set(constants.MODEL_LOCKED["lora"]["target_modules"]):
                raise ModelGateError(f"arm {arm}: unexpected target_modules {cfg.target_modules}")
    elif arm == "full_ft":
        vis_trainable = [n for n, _ in trainable if ".vision_model." in n]
        proj_trainable = [n for n, _ in trainable if ".visual_projection." in n]
        if not vis_trainable or not proj_trainable:
            raise ModelGateError(
                f"full_ft requires trainable vision_model and visual_projection"
            )

    return int(sum(p.numel() for _, p in trainable))


def trainable_state_dict(model: Any) -> dict[str, Any]:
    """Return a CPU state_dict containing only trainable parameters.

    Frozen CLIP weights and the unused text tower are excluded, keeping LoRA
    checkpoints ~2-10 MB instead of ~600 MB and excluding unused text weights
    from Full FT checkpoints.
    """
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def load_trainable_state_dict(model: Any, state_dict: dict[str, Any]) -> None:
    """Load trainable weights (or a full legacy state_dict) into ``model``."""
    model.load_state_dict(state_dict, strict=False)
