# Pinned Waterbirds dataset loading and image decode verification (Stage 2).
# The parquet files live under data/ in the HF repository grodino/waterbirds
# at the pinned revision. Hashes are verified BEFORE any parsing. Only the
# train and validation splits are parsed/decoded in Stage 2; the test
# parquet is accessed only for integrity-only SHA-256 streaming.

from __future__ import annotations

import io
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from ..storage.atomic import sha256_file

HF_BASE = 'https://huggingface.co/datasets'


def parquet_filename(split):
    return f'{split}-00000-of-00001.parquet'


def parquet_url(repository, revision, split):
    prefix = HF_BASE + '/' + repository + '/resolve/' + revision + '/data/'
    return prefix + parquet_filename(split)


def local_parquet_path(cache_root, split):
    return Path(cache_root) / 'raw' / parquet_filename(split)


def download_split(repository, revision, split, cache_root):
    # Download one pinned parquet file; hash verification is separate.
    import urllib.request
    path = local_parquet_path(cache_root, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    url = parquet_url(repository, revision, split)
    with urllib.request.urlopen(url, timeout=120) as response, path.open('wb') as fh:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    return path


def verify_parquet_sha256(path, expected_sha256):
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f'SHA-256 mismatch for {path}: {actual} != {expected_sha256}')
    return actual


def load_rows(path, split):
    # Normalize rows to {id, group, image_bytes, y, a, row_index}.
    # Group identity is (y, a) with y=label and a=place.
    table = pq.read_table(path)
    columns = set(table.column_names)
    for needed in ('image', 'label', 'place'):
        if needed not in columns:
            raise ValueError(f'unexpected parquet schema: {sorted(columns)}')
    data = table.to_pylist()
    id_column = None
    for candidate in ('id', 'filename', 'image_id', 'path', 'file'):
        if candidate in columns:
            id_column = candidate
            break
    rows = []
    for idx, item in enumerate(data):
        y = int(item['label'])
        a = int(item['place'])
        image = item['image']
        if isinstance(image, dict):
            image = image.get('bytes')
        if not isinstance(image, (bytes, bytearray)):
            raise ValueError(f'image field is not bytes in row {idx}')
        if id_column is not None:
            image_id = str(item[id_column])
        else:
            image_id = f'{split}:{idx:06d}'
        rows.append({'id': image_id, 'group': f'{y},{a}', 'y': y, 'a': a,
                     'row_index': idx, 'image_bytes': bytes(image)})
    return rows


def decode_verify_images(rows):
    # Fully decode every image; no silent exclusions.
    failures = []
    for row in rows:
        try:
            with Image.open(io.BytesIO(row['image_bytes'])) as im:
                im.load()
        except Exception as exc:
            failures.append({'id': row['id'], 'error': str(exc)})
    decoded = len(rows) - len(failures)
    return {'decoded': decoded, 'attempted': len(rows), 'failures': failures}
