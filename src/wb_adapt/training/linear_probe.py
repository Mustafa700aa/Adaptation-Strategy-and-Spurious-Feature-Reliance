# Linear-probe head training on cached frozen features. Implements the
# locked protocol: AdamW (weight decay 0.01 on weights only), 20 epochs,
# physical batch 16 x gradient accumulation 2 (final window normalized by
# its actual example count), linear warmup 10 percent then cosine decay,
# global-norm gradient clipping 1.0, unweighted cross-entropy. The pilot
# uses a documented provisional learning rate (1e-3); formal LP learning-
# rate selection is Stage 5.

from __future__ import annotations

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


def fit_linear_probe(X_train, y_train, X_val, y_val, groups_val,
                     lr=PILOT_LR, seed=2701, epochs=EPOCHS):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=int)
    n, d = X_train.shape
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    W = rng.normal(0.0, 0.02, size=(d, 2))
    b = np.zeros(2, dtype=np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mB = np.zeros_like(b); vB = np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    order_rng = np.random.Generator(np.random.PCG64(int(seed)))
    micro_per_epoch = int(np.ceil(n / PHYSICAL_BATCH))
    steps_per_epoch = int(np.ceil(micro_per_epoch / ACCUM))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(WARMUP_FRACTION * total_steps))
    step = 0
    history = []
    for epoch in range(epochs):
        perm = order_rng.permutation(n)
        micro = [perm[i:i + PHYSICAL_BATCH] for i in range(0, n, PHYSICAL_BATCH)]
        for w0 in range(0, len(micro), ACCUM):
            window = micro[w0:w0 + ACCUM]
            window_size = sum(len(ix) for ix in window)
            gW = np.zeros_like(W); gB = np.zeros_like(b)
            loss_sum = 0.0
            for ix in window:
                Xb = X_train[ix]; yb = y_train[ix]
                logits = Xb @ W + b
                z = logits - logits.max(axis=1, keepdims=True)
                ez = np.exp(z)
                p = ez / ez.sum(axis=1, keepdims=True)
                loss_sum += -np.log(p[np.arange(len(yb)), yb] + 1e-12).sum()
                p[np.arange(len(yb)), yb] -= 1.0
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
            mWh = mW / (1 - beta1 ** step); vWh = vW / (1 - beta2 ** step)
            mBh = mB / (1 - beta1 ** step); vBh = vB / (1 - beta2 ** step)
            W = W - lr_t * (mWh / (np.sqrt(vWh) + eps)) - lr_t * WEIGHT_DECAY * W
            b = b - lr_t * (mBh / (np.sqrt(vBh) + eps))
        pred = _predict(W, b, X_val)
        entry = classification_report(y_val, pred, groups_val)
        entry['epoch'] = epoch + 1
        entry['train_loss'] = float(train_loss)
        entry['lr_at_step'] = step
        history.append(entry)
    return {'W': W, 'b': b, 'history': history, 'lr': lr, 'seed': int(seed),
            'epochs': epochs, 'provisional_lr': True}
