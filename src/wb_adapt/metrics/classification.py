# Classification metrics (Phase 3 Section 7). TDWA uses the fixed
# original-training-distribution weights and is never pooled accuracy.

from __future__ import annotations

import numpy as np

from .. import constants

GROUP_ORDER = ('0,0', '0,1', '1,0', '1,1')
_GROUP_KEY = {'0,0': 'landbird_on_land', '0,1': 'landbird_on_water',
              '1,0': 'waterbird_on_land', '1,1': 'waterbird_on_water'}


def group_label(y, a):
    return f'{int(y)},{int(a)}'


def per_group_accuracy(y_true, y_pred, groups):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = list(groups)
    acc = {}
    for g in GROUP_ORDER:
        mask = np.array([gr == g for gr in groups])
        n = int(mask.sum())
        if n == 0:
            acc[g] = None
            continue
        acc[g] = float((y_true[mask] == y_pred[mask]).mean())
    return acc


def worst_group_accuracy(y_true, y_pred, groups):
    acc = per_group_accuracy(y_true, y_pred, groups)
    values = [v for v in acc.values() if v is not None]
    return min(values)


def tdwa(y_true, y_pred, groups):
    acc = per_group_accuracy(y_true, y_pred, groups)
    weights = constants.PROTOCOL_LOCKED['tdwa_weights']
    total = 0.0
    for g in GROUP_ORDER:
        if acc[g] is not None:
            total += acc[g] * weights[_GROUP_KEY[g]]
    return total


def pooled_accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def accuracy_gap(y_true, y_pred, groups):
    acc = per_group_accuracy(y_true, y_pred, groups)
    values = [v for v in acc.values() if v is not None]
    return float(max(values) - min(values))


def classification_report(y_true, y_pred, groups):
    return {
        'per_group': per_group_accuracy(y_true, y_pred, groups),
        'wga': worst_group_accuracy(y_true, y_pred, groups),
        'tdwa': tdwa(y_true, y_pred, groups),
        'pooled': pooled_accuracy(y_true, y_pred),
        'gap': accuracy_gap(y_true, y_pred, groups),
    }
