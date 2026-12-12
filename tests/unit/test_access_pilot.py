# Tests for the Stage 3 audited data access on a synthetic parquet.

import io
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from wb_adapt.data.access import DataAccess
from wb_adapt.storage.atomic import sha256_file
from wb_adapt.storage.sealed_test import AccessAudit, SealedTestAccessError


def make_synthetic_parquet(root, split, n_per_group=2, image_size=40):
    raw_dir = root / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / (split + '-00000-of-00001.parquet')
    images, ys, aas = [], [], []
    for y in (0, 1):
        for a in (0, 1):
            for i in range(n_per_group):
                arr = np.full((image_size, image_size, 3),
                              10 * y + 5 * a + i, dtype=np.uint8)
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format='PNG')
                images.append(buf.getvalue())
                ys.append(y)
                aas.append(a)
    table = pa.table({'image': images, 'label': ys, 'place': aas})
    pq.write_table(table, path)
    return path


def make_access(tmp_path):
    p = make_synthetic_parquet(tmp_path, 'train')
    expected = {'parquet_sha256': {p.name: sha256_file(p)}}
    cfg = SimpleNamespace(paths={'dataset_cache': str(tmp_path)})
    audit = AccessAudit(tmp_path / 'audit.jsonl')
    return DataAccess(cfg, expected, audit), audit


def test_access_loads_train(tmp_path):
    access, _ = make_access(tmp_path)
    rows = access.load_rows('train', purpose='unit-test')
    assert len(rows) == 8
    assert all(r['group'] in ('0,0', '0,1', '1,0', '1,1') for r in rows)


def test_access_denies_test_and_audits(tmp_path):
    access, audit = make_access(tmp_path)
    with pytest.raises(SealedTestAccessError):
        access.load_rows('test', purpose='unit-test')
    lines = audit.path.read_text(encoding='utf-8').strip().splitlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event['event'] == 'access_denied'
    assert event['split'] == 'test'


def test_access_hash_mismatch_stops(tmp_path):
    access, _ = make_access(tmp_path)
    keys = list(access.expected['parquet_sha256'])
    access.expected['parquet_sha256'] = {k: '0' * 64 for k in keys}
    with pytest.raises(ValueError):
        access.load_rows('train', purpose='unit-test')
