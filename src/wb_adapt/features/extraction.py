# Split-feature extraction with pre-freeze guards, plus the pixel-level
# processor equivalence check for the uint8-crop pipeline. Test-split
# extraction is refused by the guard and audited.

from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image

from .. import constants
from ..data.preprocessing import (normalize_batch, preprocess_to_uint8,
                                    preprocessing_hash)
from .cache import save_features


def extract_split_features(data_access, pre_eval, model, extract_fn, split,
                            device='cpu', out_path=None, batch_size=64):
    # Guard first: test features are forbidden before the release gate.
    pre_eval.request_features(split)
    rows = data_access.load_rows(split, purpose='feature_extraction')
    ids, groups, ys, aa, chunks = [], [], [], [], []
    t0 = time.time()
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        crops = [preprocess_to_uint8(r['image_bytes']) for r in chunk]
        pixel = np.stack([normalize_batch(c) for c in crops])
        chunks.append(extract_fn(model, pixel, device))
        ids.extend(r['id'] for r in chunk)
        groups.extend(r['group'] for r in chunk)
        ys.extend(r['y'] for r in chunk)
        aa.extend(r['a'] for r in chunk)
    features = np.concatenate(chunks, axis=0)
    metadata = {
        'model_id': constants.MODEL_LOCKED['model_id'],
        'model_revision': constants.MODEL_LOCKED['revision'],
        'preprocessing_hash': preprocessing_hash(),
        'split': split,
        'count': len(ids),
        'feature_dim': int(features.shape[1]),
        'l2_normalized': True,
        'extract_seconds': float(time.time() - t0),
    }
    if out_path is not None:
        save_features(out_path, ids, groups, ys, aa, features, metadata)
    return {'ids': ids, 'groups': groups, 'y': ys, 'a': aa,
            'features': features, 'metadata': metadata}


def preprocessing_equivalence_check(processor, image_bytes_list):
    # Max abs difference in NORMALIZED PIXEL space between the uint8-crop
    # pipeline and the pinned CLIPProcessor. Must be ~0 (< 1e-4) before
    # the cached pipeline is trusted; run on Colab before extraction.
    pil_images = []
    for raw in image_bytes_list:
        with Image.open(io.BytesIO(raw)) as im:
            pil_images.append(im.convert('RGB'))
    ref = processor(images=pil_images, return_tensors='np')['pixel_values']
    mine = np.stack([normalize_batch(preprocess_to_uint8(raw))
                     for raw in image_bytes_list])
    return float(np.abs(ref.astype(np.float32) - mine).max())
