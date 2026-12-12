# Tests for nested minority-group subsets (Phase 3 Sections 3.1-3.3).

import pytest

from wb_adapt import constants
from wb_adapt.data.subsets import (create_majority_manifest,
                                   create_replicate_subsets,
                                   subset_total_count)

LEVELS_QUOTA = {100: {'0,1': 184, '1,0': 56},
                25: {'0,1': 46, '1,0': 14},
                10: {'0,1': 18, '1,0': 6},
                5: {'0,1': 9, '1,0': 3}}


def make_train_rows():
    rows = []
    quotas = {'0,0': 3498, '0,1': 184, '1,0': 56, '1,1': 1057}
    for group, n in quotas.items():
        for i in range(n):
            rows.append({'id': group + '#' + str(i).zfill(5), 'group': group})
    return rows


def test_majority_manifest_counts(tmp_path):
    m = create_majority_manifest(make_train_rows(), tmp_path / 'maj.json')
    assert len(m['majority_group_ids']['0,0']) == 3498
    assert len(m['majority_group_ids']['1,1']) == 1057


def test_majority_wrong_counts_raise(tmp_path):
    rows = [r for r in make_train_rows()
            if not r['id'].endswith('00000')]
    with pytest.raises(ValueError):
        create_majority_manifest(rows, tmp_path / 'maj.json')


def test_locked_rounded_quotas_used_directly(tmp_path):
    m = create_replicate_subsets(make_train_rows(), 1, 1701, 2701,
                                  LEVELS_QUOTA, tmp_path / 'r1.json')
    for level, quota in LEVELS_QUOTA.items():
        for group, want in quota.items():
            assert len(m['levels'][str(level)][group]) == want


def test_nested_containment_and_totals(tmp_path):
    m = create_replicate_subsets(make_train_rows(), 1, 1701, 2701,
                                  LEVELS_QUOTA, tmp_path / 'r1.json')
    totals = {level: subset_total_count(m, level) for level in (100, 25, 10, 5)}
    assert totals == {100: 4795, 25: 4615, 10: 4579, 5: 4567}
    for group in ('0,1', '1,0'):
        full = m['minority_shuffled_ids'][group]
        for small, big in ((5, 10), (10, 25), (25, 100)):
            assert set(m['levels'][str(small)][group]).issubset(
                m['levels'][str(big)][group])
        assert m['levels']['100'][group] == full


def test_replicate_determinism_and_seed_variation(tmp_path):
    rows = make_train_rows()
    a = create_replicate_subsets(rows, 1, 1701, 2701, LEVELS_QUOTA, tmp_path / 'a.json')
    a2 = create_replicate_subsets(rows, 1, 1701, 2701, LEVELS_QUOTA, tmp_path / 'a2.json')
    b = create_replicate_subsets(rows, 2, 1702, 2702, LEVELS_QUOTA, tmp_path / 'b.json')
    assert a['minority_shuffled_ids'] == a2['minority_shuffled_ids']
    assert a['minority_shuffled_ids'] != b['minority_shuffled_ids']


def test_seeds_match_locked_protocol(tmp_path):
    rows = make_train_rows()
    for rep in (1, 2, 3, 4, 5):
        out = tmp_path / ('r' + str(rep) + '.json')
        m = create_replicate_subsets(
            rows, rep, constants.PROTOCOL_LOCKED['subset_seeds'][rep - 1],
            constants.PROTOCOL_LOCKED['training_seeds'][rep - 1],
            LEVELS_QUOTA, out)
        assert m['subset_seed'] == 1700 + rep
        assert m['training_seed'] == 2700 + rep
        assert m['replicate'] == rep
