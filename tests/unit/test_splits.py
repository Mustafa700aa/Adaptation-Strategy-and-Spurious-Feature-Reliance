# Tests for the fixed validation partition (Phase 3 Section 6.1).

import pytest

from wb_adapt.data.splits import create_validation_partition

EXPECTED_PARTITION = {
    'seed': 20261211,
    'selection_half': {'0,0': 234, '0,1': 233, '1,0': 67, '1,1': 67},
    'dfr_half': {'0,0': 233, '0,1': 233, '1,0': 66, '1,1': 66},
}


def make_rows():
    rows = []
    quotas = {'0,0': 467, '0,1': 466, '1,0': 133, '1,1': 133}
    for group, n in quotas.items():
        for i in range(n):
            rows.append({'id': group + '#' + str(i).zfill(4), 'group': group})
    return rows


def test_partition_exact_quotas_and_disjoint_halves(tmp_path):
    manifest = create_validation_partition(
        make_rows(), EXPECTED_PARTITION, tmp_path / 'split.json')
    sel = manifest['selection_half_ids']
    dfr = manifest['dfr_half_ids']
    assert len(sel) == 601
    assert len(dfr) == 598
    assert not set(sel) & set(dfr)
    assert manifest['counts']['selection_half'] == {
        '0,0': 234, '0,1': 233, '1,0': 67, '1,1': 67}
    assert manifest['counts']['dfr_half'] == {
        '0,0': 233, '0,1': 233, '1,0': 66, '1,1': 66}
    assert manifest['seed'] == 20261211


def test_partition_is_deterministic(tmp_path):
    rows = make_rows()
    a = create_validation_partition(rows, EXPECTED_PARTITION, tmp_path / 'a.json')
    b = create_validation_partition(rows, EXPECTED_PARTITION, tmp_path / 'b.json')
    assert a['selection_half_ids'] == b['selection_half_ids']
    assert a['dfr_half_ids'] == b['dfr_half_ids']


def test_partition_covers_every_image_exactly_once(tmp_path):
    rows = make_rows()
    manifest = create_validation_partition(rows, EXPECTED_PARTITION, tmp_path / 's.json')
    union = set(manifest['selection_half_ids']) | set(manifest['dfr_half_ids'])
    assert union == {r['id'] for r in rows}
    assert len(union) == 1199


def test_group_quota_order_follows_locked_group_order(tmp_path):
    manifest = create_validation_partition(
        make_rows(), EXPECTED_PARTITION, tmp_path / 's.json')
    order = tuple(manifest['counts']['selection_half'][g]
                  for g in manifest['group_order'])
    assert order == (234, 233, 67, 67)


def test_bad_quota_raises(tmp_path):
    bad = dict(EXPECTED_PARTITION)
    bad['selection_half'] = {'0,0': 999, '0,1': 233, '1,0': 67, '1,1': 67}
    with pytest.raises(ValueError):
        create_validation_partition(make_rows(), bad, tmp_path / 'x.json')


def test_wrong_totals_raise(tmp_path):
    rows = make_rows()
    rows.pop()
    with pytest.raises(ValueError):
        create_validation_partition(rows, EXPECTED_PARTITION, tmp_path / 'x.json')
