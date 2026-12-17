# Stage 2 data commands. All test-set access is integrity-only SHA-256
# streaming through the audited sealed-test interface; train and validation
# are parsed and decode-verified. Hashes are always verified BEFORE any
# parquet parsing, and any mismatch stops execution.

from __future__ import annotations

import json
from pathlib import Path

from . import constants
from .config import load_configs
from .data import dataset, integrity, splits, subsets
from .storage.atomic import atomic_write_json
from .storage.sealed_test import AccessAudit, PreFreezeDataAccess, Split

MANIFEST_DIR = 'data_manifest'


def _repo_root(args) -> Path:
    return Path(args.repo_root).resolve()


def _expected_manifest(repo_root: Path) -> dict:
    path = repo_root / MANIFEST_DIR / 'expected_dataset.json'
    with path.open('r', encoding='utf-8') as fh:
        return json.load(fh)


def _rows(cfg, expected, split):
    path = dataset.local_parquet_path(Path(cfg.paths['dataset_cache']), split)
    dataset.verify_parquet_sha256(path, expected['parquet_sha256'][path.name])
    rows = dataset.load_rows(path, split)
    integrity.verify_split_counts(rows, split, expected)
    return rows


def _audit(cfg) -> AccessAudit:
    return AccessAudit(Path(cfg.paths['work_root']) / 'access_audit.jsonl')


def _levels_quota(expected) -> dict:
    return {int(k): v for k, v in expected['minority_group_levels'].items()}


def cmd_data_download(args) -> int:
    repo_root = _repo_root(args)
    cfg = load_configs(repo_root, args.profile)
    expected = _expected_manifest(repo_root)
    cache_root = Path(cfg.paths['dataset_cache'])
    repo = expected['dataset']['repository']
    rev = expected['dataset']['revision']
    results = {}
    for split in ('train', 'validation', 'test'):
        path = dataset.local_parquet_path(cache_root, split)
        want = expected['parquet_sha256'][path.name]
        if path.is_file():
            if split == 'test':
                digest = PreFreezeDataAccess(_audit(cfg)).integrity_sha256(
                    Split.TEST, path)
            else:
                from .storage.atomic import sha256_file
                digest = sha256_file(path)
            if digest == want:
                results[split] = {'path': str(path), 'status': 'cached', 'sha256': digest}
                continue
        downloaded = dataset.download_split(repo, rev, split, cache_root)
        if split == 'test':
            digest = PreFreezeDataAccess(_audit(cfg)).integrity_sha256(
                Split.TEST, downloaded)
        else:
            digest = dataset.verify_parquet_sha256(downloaded, want)
        if digest != want:
            print(f'SHA-256 mismatch after downloading {split}')
            return 1
        results[split] = {'path': str(downloaded), 'status': 'downloaded', 'sha256': digest}
    print(json.dumps({'repository': repo, 'revision': rev, 'splits': results}, indent=2))
    return 0


def cmd_data_verify(args) -> int:
    repo_root = _repo_root(args)
    cfg = load_configs(repo_root, args.profile)
    expected = _expected_manifest(repo_root)
    report = {'repository': expected['dataset']['repository'],
              'revision': expected['dataset']['revision'],
              'sha256': {}, 'counts': {}, 'decode': {}}
    for split in ('train', 'validation', 'test'):
        path = dataset.local_parquet_path(Path(cfg.paths['dataset_cache']), split)
        if not path.is_file():
            print('missing parquet for split ' + split + ': ' + str(path))
            return 1
        if split == 'test':
            access = PreFreezeDataAccess(_audit(cfg))
            digest = access.integrity_sha256(Split.TEST, path)
        else:
            digest = dataset.verify_parquet_sha256(
                path, expected['parquet_sha256'][path.name])
        want = expected['parquet_sha256'][path.name]
        if digest != want:
            print('SHA-256 mismatch for ' + split + '; refusing to continue')
            return 1
        report['sha256'][split] = digest
    for split in ('train', 'validation'):
        rows = _rows(cfg, expected, split)
        report['counts'][split] = integrity.group_counts(rows)
        report['decode'][split] = dataset.decode_verify_images(rows)
        failures = report['decode'][split]['failures']
        if failures:
            print('decode failures in ' + split + ': ' + str(len(failures)))
            return 1
    report['test_parsed'] = False
    out = repo_root / MANIFEST_DIR / 'dataset_integrity_report.json'
    atomic_write_json(out, report)
    print(json.dumps(report, indent=2, default=str))
    return 0



def cmd_create_validation_split(args) -> int:
    repo_root = _repo_root(args)
    cfg = load_configs(repo_root, args.profile)
    expected = _expected_manifest(repo_root)
    rows = _rows(cfg, expected, 'validation')
    out = repo_root / MANIFEST_DIR / 'validation_split.json'
    manifest = splits.create_validation_partition(
        rows, expected['validation_partition'], out)
    summary = {'selection_half': len(manifest['selection_half_ids']),
               'dfr_half': len(manifest['dfr_half_ids']),
               'counts': manifest['counts']}
    print(json.dumps(summary, indent=2))
    return 0


def cmd_create_subsets(args) -> int:
    repo_root = _repo_root(args)
    cfg = load_configs(repo_root, args.profile)
    expected = _expected_manifest(repo_root)
    rows = _rows(cfg, expected, 'train')
    manifest_dir = repo_root / MANIFEST_DIR / 'subsets'
    manifest_dir.mkdir(parents=True, exist_ok=True)
    majority = subsets.create_majority_manifest(
        rows, manifest_dir / 'majority_train_ids.json')
    quota = _levels_quota(expected)
    train_counts = constants.DATASET_LOCKED['group_counts']['train']
    majority_total = int(train_counts['0,0']) + int(train_counts['1,1'])
    subset_seeds = constants.PROTOCOL_LOCKED['subset_seeds']
    training_seeds = constants.PROTOCOL_LOCKED['training_seeds']
    summary = {}
    for rep in range(1, 6):
        out = manifest_dir / ('replicate_' + str(rep) + '.json')
        m = subsets.create_replicate_subsets(
            rows, rep, subset_seeds[rep - 1], training_seeds[rep - 1],
            quota, out)
        totals = {}
        for level in (100, 25, 10, 5):
            totals[level] = subsets.subset_total_count(m, level)
            want = majority_total + sum(int(v) for v in quota[level].values())
            if totals[level] != want:
                print('totals mismatch for replicate ' + str(rep))
                return 1
        summary[rep] = {'subset_seed': subset_seeds[rep - 1],
                        'training_seed': training_seeds[rep - 1],
                        'totals': totals}
    majority_summary = {g: len(v) for g, v in majority['majority_group_ids'].items()}
    print(json.dumps({'majority': majority_summary, 'replicates': summary},
                     indent=2))
    return 0


def cmd_verify_subsets(args) -> int:
    repo_root = _repo_root(args)
    cfg = load_configs(repo_root, args.profile)
    expected = _expected_manifest(repo_root)
    quota = _levels_quota(expected)
    vpath = repo_root / MANIFEST_DIR / 'validation_split.json'
    with vpath.open('r', encoding='utf-8') as fh:
        v = json.load(fh)
    sel = set(v['selection_half_ids'])
    dfr = set(v['dfr_half_ids'])
    assert len(sel) == 601 and len(dfr) == 598 and not sel & dfr
    mpath = repo_root / MANIFEST_DIR / 'subsets' / 'majority_train_ids.json'
    with mpath.open('r', encoding='utf-8') as fh:
        maj = json.load(fh)
    assert len(maj['majority_group_ids']['0,0']) == 3498
    assert len(maj['majority_group_ids']['1,1']) == 1057
    rows = _rows(cfg, expected, 'train')
    actual_minority = {}
    for group in ('0,1', '1,0'):
        actual_minority[group] = {r['id'] for r in rows if r['group'] == group}
    subset_seeds = constants.PROTOCOL_LOCKED['subset_seeds']
    training_seeds = constants.PROTOCOL_LOCKED['training_seeds']
    verified = {}
    for rep in range(1, 6):
        rpath = repo_root / MANIFEST_DIR / 'subsets' / ('replicate_' + str(rep) + '.json')
        with rpath.open('r', encoding='utf-8') as fh:
            m = json.load(fh)
        assert m['replicate'] == rep
        assert m['subset_seed'] == subset_seeds[rep - 1]
        assert m['training_seed'] == training_seeds[rep - 1]
        for group in ('0,1', '1,0'):
            shuffled = m['minority_shuffled_ids'][group]
            assert set(shuffled) == actual_minority[group]
            assert len(shuffled) == int(quota[100][group])
            for small, big in ((5, 10), (10, 25), (25, 100)):
                assert set(m['levels'][str(small)][group]).issubset(
                    m['levels'][str(big)][group])
            for level in (100, 25, 10, 5):
                assert len(m['levels'][str(level)][group]) == int(quota[level][group])
        totals = {}
        for level in (100, 25, 10, 5):
            totals[level] = subsets.subset_total_count(m, level)
        verified[rep] = {'subset_seed': m['subset_seed'], 'totals': totals}
    print(json.dumps({'validation': {'selection_half': len(sel), 'dfr_half': len(dfr)},
                      'majority_counts': {g: len(v) for g, v in maj['majority_group_ids'].items()},
                      'replicates_verified': verified}, indent=2))
    return 0
