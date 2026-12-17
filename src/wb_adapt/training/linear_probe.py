# Linear-probe head training on cached frozen features. Implements the
# locked protocol: AdamW (weight decay 0.01 on weights only), 20 epochs,
# physical batch 16 x gradient accumulation 2 (final window normalized by
# its actual example count), linear warmup 10 percent then cosine decay,
# global-norm gradient clipping 1.0, unweighted or class-weighted CE.

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from ..metrics.classification import classification_report

EPOCHS = 20
PHYSICAL_BATCH = 16
ACCUM = 2
WARMUP_FRACTION = 0.10
WEIGHT_DECAY = 0.01
CLIP_NORM = 1.0
PILOT_LR = 1e-3


def _predict(W, b, X):
    return (X @ W + b).argmax(axis=1)


def compute_class_weights(ys) -> dict[str, float]:
    """Compute balanced class weights w_c = N / (2 * N_c) (Phase 3 Section 5.1)."""
    arr = np.asarray(ys, dtype=int)
    n = int(arr.size)
    if n == 0:
        raise ValueError("cannot compute class weights on empty labels")
    n0 = int((arr == 0).sum())
    n1 = int((arr == 1).sum())
    if n0 == 0 or n1 == 0:
        raise ValueError(f"both classes must be present, got n0={n0}, n1={n1}")
    return {"0": float(n / (2.0 * n0)), "1": float(n / (2.0 * n1))}


def _normalize_weights(class_weights: Any) -> np.ndarray | None:
    if class_weights is None:
        return None
    if isinstance(class_weights, dict):
        w0 = float(class_weights["0"] if "0" in class_weights else class_weights[0])
        w1 = float(class_weights["1"] if "1" in class_weights else class_weights[1])
        return np.array([w0, w1], dtype=np.float64)
    arr = np.asarray(class_weights, dtype=np.float64)
    if arr.shape != (2,):
        raise ValueError(f"class_weights must have shape (2,), got {arr.shape}")
    return arr


def head_sha256(W: np.ndarray, b: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(W, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(b, dtype=np.float64).tobytes())
    return h.hexdigest()


def fit_linear_probe(
    X_train,
    y_train,
    X_val,
    y_val,
    groups_val,
    lr=PILOT_LR,
    seed=2701,
    epochs=EPOCHS,
    *,
    class_weights=None,
    provisional_lr: bool = True,
):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=int)
    cw = _normalize_weights(class_weights)
    n, d = X_train.shape
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    W = rng.normal(0.0, 0.02, size=(d, 2))
    b = np.zeros(2, dtype=np.float64)
    init_sha = head_sha256(W, b)

    mW = np.zeros_like(W)
    vW = np.zeros_like(W)
    mB = np.zeros_like(b)
    vB = np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    order_rng = np.random.Generator(np.random.PCG64(int(seed)))
    micro_per_epoch = int(np.ceil(n / PHYSICAL_BATCH))
    steps_per_epoch = int(np.ceil(micro_per_epoch / ACCUM))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(WARMUP_FRACTION * total_steps))
    step = 0
    final_window_size = 0
    history = []

    best_a_score = -1.0
    best_b_score = -1.0
    rule_a_epoch = 1
    rule_b_epoch = 1
    W_a, b_a = W.copy(), b.copy()
    W_b, b_b = W.copy(), b.copy()

    for epoch in range(epochs):
        perm = order_rng.permutation(n)
        micro = [perm[i : i + PHYSICAL_BATCH] for i in range(0, n, PHYSICAL_BATCH)]
        for w0 in range(0, len(micro), ACCUM):
            window = micro[w0 : w0 + ACCUM]
            window_size = sum(len(ix) for ix in window)
            final_window_size = window_size
            gW = np.zeros_like(W)
            gB = np.zeros_like(b)
            loss_sum = 0.0
            for ix in window:
                Xb = X_train[ix]
                yb = y_train[ix]
                logits = Xb @ W + b
                z = logits - logits.max(axis=1, keepdims=True)
                ez = np.exp(z)
                p = ez / ez.sum(axis=1, keepdims=True)
                ce = -np.log(p[np.arange(len(yb)), yb] + 1e-12)
                p[np.arange(len(yb)), yb] -= 1.0
                if cw is not None:
                    sw = cw[yb]
                    ce = ce * sw
                    p = p * sw[:, None]
                loss_sum += float(ce.sum())
                gW += Xb.T @ p
                gB += p.sum(axis=0)
            gW /= window_size
            gB /= window_size
            train_loss = loss_sum / window_size
            gnorm = float(np.sqrt((gW * gW).sum() + (gB * gB).sum()))
            if gnorm > CLIP_NORM:
                scale = CLIP_NORM / gnorm
                gW *= scale
                gB *= scale
            step += 1
            if step <= warmup_steps:
                lr_t = lr * step / warmup_steps
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_t = lr * 0.5 * (1.0 + np.cos(np.pi * prog))
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW * gW
            mB = beta1 * mB + (1 - beta1) * gB
            vB = beta2 * vB + (1 - beta2) * gB * gB
            mWh = mW / (1 - beta1**step)
            vWh = vW / (1 - beta2**step)
            mBh = mB / (1 - beta1**step)
            vBh = vB / (1 - beta2**step)
            W = W - lr_t * (mWh / (np.sqrt(vWh) + eps)) - lr_t * WEIGHT_DECAY * W
            b = b - lr_t * (mBh / (np.sqrt(vBh) + eps))

        pred = _predict(W, b, X_val)
        entry = classification_report(y_val, pred, groups_val)
        entry["epoch"] = epoch + 1
        entry["train_loss"] = float(train_loss)
        entry["lr_at_step"] = step
        history.append(entry)

        if entry["tdwa"] > best_a_score:
            best_a_score = entry["tdwa"]
            rule_a_epoch = epoch + 1
            W_a, b_a = W.copy(), b.copy()
        if entry["wga"] > best_b_score:
            best_b_score = entry["wga"]
            rule_b_epoch = epoch + 1
            W_b, b_b = W.copy(), b.copy()

    return {
        "W": W,
        "b": b,
        "W_rule_a": W_a,
        "b_rule_a": b_a,
        "W_rule_b": W_b,
        "b_rule_b": b_b,
        "rule_a_epoch": rule_a_epoch,
        "rule_b_epoch": rule_b_epoch,
        "initial_head_sha256": init_sha,
        "optimizer_steps": step,
        "final_window_size": final_window_size,
        "history": history,
        "lr": float(lr),
        "seed": int(seed),
        "epochs": int(epochs),
        "provisional_lr": bool(provisional_lr),
    }
