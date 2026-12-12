# Integration checks against the real Stage 2 pipeline outputs.
# These run after the wb-adapt data commands have been executed.

import json
from pathlib import Path

import pytest
from conftest import REPO_ROOT

MANIFEST = REPO_ROOT / 'data_manifest'


@pytest.fixture(scope='module')
def expected():
    with (MANIFEST / 'expected_dataset.json').open('r', encoding='utf-8') as fh:
        return json.load(fh)


def _load(name):
    path = MANIFEST / name
    if not path.is_file():
        pytest.skip('run the wb-adapt data pipeline before this test')
    with path.open('r', encoding='utf-8') as fh:
        return json.load(fh)


def test_hashes_match_locked_values(expected):
    report = _load('dataset_integrity_report.json')
    for split in ('train', 'validation', 'test'):
        key = split + '-00000-of-00001.parquet'
        assert report['sha256'][split] == expected['parquet_sha256'][key]


def test_no_test_parsing_or_decoding_occurred():
    report = _load('dataset_integrity_report.json')
    assert report['test_parsed'] is False
    assert 'test' not in report['counts']
    assert 'test' not in report['decode']


def test_all_train_validation_images_decoded(expected):
    report = _load('dataset_integrity_report.json')
    for split in ('train', 'validation'):
        d = report['decode'][split]
        assert d['attempted'] == expected['groups'][split]['total']
        assert d['failures'] == []
        assert d['decoded'] == d['attempted']


def test_group_counts_match_locked_values(expected):
    report = _load('dataset_integrity_report.json')
    for split in ('train', 'validation'):
        for group, want in expected['groups'][split].items():
            if group == 'total':
                continue
            assert report['counts'][split][group] == want


def test_validation_partition_manifest(expected):
    v = _load('validation_split.json')
    assert len(v['selection_half_ids']) == 601
    assert len(v['dfr_half_ids']) == 598
    sel = set(v['selection_half_ids'])
    dfr = set(v['dfr_half_ids'])
    assert not sel & dfr
    assert v['seed'] == expected['validation_partition']['seed']
    for group, quota in expected['validation_partition']['selection_half'].items():
        if group == 'total':
            continue
        assert v['counts']['selection_half'][group] == quota


def test_replicate_subset_manifests(expected):
    quota = {int(k): val for k, val in expected['minority_group_levels'].items()}
    for rep in (1, 2, 3, 4, 5):
        name = 'subsets/replicate_' + str(rep) + '.json'
        m = _load(name)
        assert m['subset_seed'] == 1700 + rep
        assert m['training_seed'] == 2700 + rep
        for level in (100, 25, 10, 5):
            for group in ('0,1', '1,0'):
                assert len(m['levels'][str(level)][group]) == quota[level][group]
        for group in ('0,1', '1,0'):
            for small, big in ((5, 10), (10, 25), (25, 100)):
                assert set(m['levels'][str(small)][group]).issubset(
                    m['levels'][str(big)][group])


def test_majority_manifest():
    m = _load('subsets/majority_train_ids.json')
    assert len(m['majority_group_ids']['0,0']) == 3498
    assert len(m['majority_group_ids']['1,1']) == 1057
