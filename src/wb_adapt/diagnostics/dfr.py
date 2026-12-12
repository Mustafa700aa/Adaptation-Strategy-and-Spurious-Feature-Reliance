# DFR and s-DFR (Phase 3 Section 8). L1/liblinear logistic heads
# refit on frozen, standardized features with group-balanced samples:
# - 5-fold group-stratified CV (seed 5701) selects C by mean held-out WGA;
#   exact ties resolve to the smaller C;
# - fold-local StandardScaler fitted only on the fold training partition;
# - identical balanced sample per fold across all C candidates;
# - final scaler on the complete fit set; ten balanced fits (66 per group,
#   seeds 3701-3710) averaged arithmetically in standardized space.

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .. import constants
from ..metrics.classification import worst_group_accuracy
from .common import (GROUP_ORDER, balanced_group_sample, group_stratified_folds,
                     smallest_group_count)

C_CANDIDATES = tuple(constants.DFR_LOCKED['c_candidates'])
MAX_ITER = constants.DFR_LOCKED['max_iter']
TOL = constants.DFR_LOCKED['tol']
CV_FOLDS = constants.DFR_LOCKED['cv_folds']
CV_SEED = constants.PROTOCOL_LOCKED['dfr_cv_seed']
FIT_SEEDS = tuple(constants.PROTOCOL_LOCKED['dfr_fit_seeds'])
PER_GROUP = constants.DFR_LOCKED['balanced_per_group']


class DFRClassifier:
    # target 'class' (DFR) or 'background' (s-DFR).
    def __init__(self, target='class'):
        if target not in ('class', 'background'):
            raise ValueError(f'unknown DFR target: {target}')
        self.target = target
        self.selected_c = None
        self.cv_log = []
        self.fit_seeds = FIT_SEEDS
        self.coef_ = None
        self.intercept_ = None
        self.classes_ = None
        self.scaler_ = None

    def _targets(self, rows):
        if self.target == 'class':
            return np.array([int(r['y']) for r in rows])
        return np.array([int(r['a']) for r in rows])

    def _make_clf(self, c):
        return LogisticRegression(penalty='l1', solver='liblinear',
                                  max_iter=MAX_ITER, tol=TOL, C=float(c))

    def fit(self, rows, features):
        X = np.asarray(features, dtype=np.float64)
        t = self._targets(rows)
        groups = [r['group'] for r in rows]
        folds = group_stratified_folds(groups, CV_FOLDS, CV_SEED)
        rng = np.random.Generator(np.random.PCG64(CV_SEED))
        scores = {float(c): [] for c in C_CANDIDATES}
        for fold_no, (train_idx, held_idx) in enumerate(folds):
            scaler = StandardScaler().fit(X[train_idx])
            Xtr = scaler.transform(X[train_idx])
            Xhe = scaler.transform(X[held_idx])
            cap = smallest_group_count(groups, train_idx)
            pos = {idx: p for p, idx in enumerate(train_idx)}
            balanced = balanced_group_sample(groups, train_idx, cap, rng)
            Xb = Xtr[[pos[i] for i in balanced]]
            tb = t[balanced]
            for c in C_CANDIDATES:
                clf = self._make_clf(c).fit(Xb, tb)
                pred = clf.predict(Xhe).tolist()
                y_sub = [int(t[i]) for i in held_idx]
                p_sub = [int(v) for v in pred]
                g_sub = [groups[i] for i in held_idx]
                wga = worst_group_accuracy(y_sub, p_sub, g_sub)
                scores[float(c)].append(wga)
                self.cv_log.append({'fold': fold_no, 'cap': int(cap),
                                    'c': float(c), 'held_wga': wga,
                                    'held_size': len(held_idx)})
        means = {c: float(np.mean(v)) for c, v in scores.items()}
        best = max(means.values())
        self.selected_c = min(c for c, m in means.items() if m == best)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        coefs, intercepts = [], []
        for seed in self.fit_seeds:
            frng = np.random.Generator(np.random.PCG64(int(seed)))
            balanced = balanced_group_sample(groups, list(range(len(rows))),
                                             PER_GROUP, frng)
            clf = self._make_clf(self.selected_c).fit(Xs[balanced], t[balanced])
            coefs.append(clf.coef_.ravel())
            intercepts.append(clf.intercept_.ravel())
            self.cv_log.append({'final_fit_seed': int(seed),
                                'balanced_rows': len(balanced),
                                'per_group': PER_GROUP})
        self.coef_ = np.mean(coefs, axis=0)
        self.intercept_ = np.mean(intercepts, axis=0)
        self.classes_ = [0, 1]
        return self

    def predict(self, features):
        X = self.scaler_.transform(np.asarray(features, dtype=np.float64))
        scores = X @ self.coef_ + self.intercept_
        return (scores.ravel() >= 0.0).astype(int)

    def report(self):
        return {'target': self.target, 'selected_c': self.selected_c,
                'fit_seeds': [int(s) for s in self.fit_seeds],
                'per_group': PER_GROUP, 'cv_folds': CV_FOLDS,
                'cv_seed': CV_SEED, 'cv_log_entries': len(self.cv_log)}


class SDFRClassifier(DFRClassifier):
    # s-DFR: background predictor; evaluation groups remain (y, a).
    def __init__(self):
        super().__init__(target='background')
