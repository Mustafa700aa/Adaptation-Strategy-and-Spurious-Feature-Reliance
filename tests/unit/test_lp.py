# Tests for the linear-probe trainer on cached synthetic features.

import numpy as np

from wb_adapt.training.linear_probe import EPOCHS, PILOT_LR, fit_linear_probe


def make_data(n_per_group=50, dim=8, seed=3):
    rng = np.random.Generator(np.random.PCG64(seed))
    X, y, groups = [], [], []
    for label in (0, 1):
        for a in (0, 1):
            for _ in range(n_per_group):
                v = rng.normal(0.0, 0.1, size=dim)
                v[0] += 5.0 * label
                X.append(v)
                y.append(label)
                groups.append(f'{label},{a}')
    return np.array(X), np.array(y), groups


def test_lp_learns_separable_problem():
    X, y, groups = make_data()
    result = fit_linear_probe(X, y, X, y, groups, lr=PILOT_LR, seed=2701)
    assert result['W'].shape == (X.shape[1], 2)
    last = result['history'][-1]
    assert last['wga'] >= 0.95
    assert len(result['history']) == EPOCHS
    assert result['provisional_lr'] is True


def test_lp_deterministic():
    X, y, groups = make_data()
    a = fit_linear_probe(X, y, X, y, groups, lr=PILOT_LR, seed=2701)
    b = fit_linear_probe(X, y, X, y, groups, lr=PILOT_LR, seed=2701)
    assert np.allclose(a['W'], b['W'])
    assert a['history'][-1]['train_loss'] == b['history'][-1]['train_loss']


def test_lp_history_records_metrics():
    X, y, groups = make_data(n_per_group=10)
    result = fit_linear_probe(X, y, X, y, groups, lr=PILOT_LR, seed=2701)
    entry = result['history'][0]
    for key in ('epoch', 'train_loss', 'wga', 'tdwa', 'pooled', 'gap'):
        assert key in entry
    assert entry['epoch'] == 1
