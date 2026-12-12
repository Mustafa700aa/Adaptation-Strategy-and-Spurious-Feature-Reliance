# Shared DFR/s-DFR helpers: group-stratified folds, fold-local
# scalers, and group-balanced sampling (Phase 3 Section 8).

from __future__ import annotations

import numpy as np

GROUP_ORDER = ('0,0', '0,1', '1,0', '1,1')


def group_stratified_folds(groups, n_folds, seed):
    # Group-stratified folds via a PCG64 generator with the given seed.
    # Returns a list of (train_idx, held_idx) sorted index lists.
    rng = np.random.Generator(np.random.PCG64(seed))
    folds = [[] for _ in range(n_folds)]
    for g in GROUP_ORDER:
        idxs = [i for i, gr in enumerate(groups) if gr == g]
        order = rng.permutation(len(idxs))
        for pos, i in enumerate(order):
            folds[pos % n_folds].append(idxs[int(i)])
    out = []
    for k in range(n_folds):
        held = sorted(folds[k])
        held_set = set(held)
        train = sorted(i for i in range(len(groups)) if i not in held_set)
        out.append((train, held))
    return out


def smallest_group_count(groups, indices):
    counts = {g: 0 for g in GROUP_ORDER}
    for i in indices:
        counts[groups[i]] += 1
    return min(counts.values())


def balanced_group_sample(groups, indices, cap, rng):
    # Up to cap per group, sampled without replacement; deterministic
    # given the rng state. Returns sorted original-row indices.
    chosen = []
    for g in GROUP_ORDER:
        pool = [i for i in indices if groups[i] == g]
        n = min(int(cap), len(pool))
        if n == 0:
            continue
        sel = rng.choice(len(pool), size=n, replace=False)
        chosen.extend(pool[int(s)] for s in sel)
    return sorted(chosen)


def held_out_wga(y_true, y_pred, groups, held_idx):
    # Worst-group accuracy restricted to the held-out fold.
    from ..metrics.classification import worst_group_accuracy
    y_sub = [y_true[i] for i in held_idx]
    p_sub = [y_pred[i] for i in held_idx]
    g_sub = [groups[i] for i in held_idx]
    return worst_group_accuracy(y_sub, p_sub, g_sub)
