# Tests for DFR/s-DFR on synthetic features (Phase 3 Section 8).

import numpy as np

from wb_adapt.diagnostics.common import (balanced_group_sample,
                                     group_stratified_folds,
                                     held_out_wga,
                                     smallest_group_count)
from wb_adapt.diagnostics.dfr import (C_CANDIDATES, DFRClassifier,
                                  FIT_SEEDS, SDFRClassifier)


def make_rows(n_per_group=33, dim=4, noise=0.05, seed=7):
    rng = np.random.Generator(np.random.PCG64(seed))
    rows, feats = [], []
    for y in (0, 1):
        for a in (0, 1):
            for _ in range(n_per_group):
                rows.append({'id': 'x', 'group': f'{y},{a}',
                             'y': y, 'a': a})
                v = rng.normal(0.0, noise, size=dim)
                v[0] += 2.0 * y
                v[1] += 2.0 * a
                feats.append(v)
    return rows, np.array(feats)


def test_folds_are_group_stratified():
    rows, _ = make_rows(n_per_group=35)
    groups = [r['group'] for r in rows]
    folds = group_stratified_folds(groups, 5, 5701)
    assert len(folds) == 5
    for train_idx, held_idx in folds:
        assert len(held_idx) == 28
        held_groups = [groups[i] for i in held_idx]
        for g in ('0,0', '0,1', '1,0', '1,1'):
            assert held_groups.count(g) == 7
        assert not set(train_idx) & set(held_idx)


def test_balanced_sample_respects_cap():
    rows, _ = make_rows(n_per_group=33)
    groups = [r['group'] for r in rows]
    idx = list(range(len(rows)))
    cap = smallest_group_count(groups, idx)
    assert cap == 33
    rng = np.random.Generator(np.random.PCG64(123))
    chosen = balanced_group_sample(groups, idx, cap, rng)
    assert len(chosen) == 4 * 33
    counts = {g: 0 for g in ('0,0', '0,1', '1,0', '1,1')}
    for i in chosen:
        counts[groups[i]] += 1
    assert set(counts.values()) == {33}


def test_held_out_wga_perfect_predictions():
    rows, _ = make_rows(n_per_group=10)
    groups = [r['group'] for r in rows]
    t = [r['y'] for r in rows]
    pred = list(t)
    folds = group_stratified_folds(groups, 2, 5701)
    _, held = folds[0]
    assert held_out_wga(t, pred, groups, held) == 1.0


def test_dfr_learns_class_target():
    rows, feats = make_rows()
    clf = DFRClassifier(target='class').fit(rows, feats)
    assert clf.selected_c in C_CANDIDATES
    pred = clf.predict(feats)
    acc = float(np.mean([int(p == r['y']) for p, r in zip(pred, rows)]))
    assert acc >= 0.95
    rep = clf.report()
    assert rep['selected_c'] == clf.selected_c
    assert rep['fit_seeds'] == [int(s) for s in FIT_SEEDS]


def test_s_dfr_learns_background_target():
    rows, feats = make_rows()
    clf = SDFRClassifier().fit(rows, feats)
    pred = clf.predict(feats)
    acc = float(np.mean([int(p == r['a']) for p, r in zip(pred, rows)]))
    assert acc >= 0.95
    assert clf.target == 'background'


def test_dfr_deterministic():
    rows, feats = make_rows()
    a = DFRClassifier().fit(rows, feats)
    b = DFRClassifier().fit(rows, feats)
    assert np.allclose(a.coef_, b.coef_)
    assert np.allclose(a.intercept_, b.intercept_)
    assert a.selected_c == b.selected_c


def test_dfr_report_and_cv_log_recorded():
    rows, feats = make_rows(n_per_group=20)
    clf = DFRClassifier().fit(rows, feats)
    folds_logged = [e for e in clf.cv_log if 'fold' in e]
    assert len(folds_logged) == 5 * len(C_CANDIDATES)
    fits_logged = [e for e in clf.cv_log if 'final_fit_seed' in e]
    assert len(fits_logged) == 10
    # With only 20 rows per group, final fits cap at 20 -> 80 rows.
    assert all(e['balanced_rows'] == 80 for e in fits_logged)
