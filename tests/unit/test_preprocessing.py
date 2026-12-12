# Tests for deterministic preprocessing and the feature cache.

import io

import numpy as np
from PIL import Image

from wb_adapt.data.preprocessing import (CLIP_MEAN, CLIP_STD,
                                    normalize_batch,
                                    preprocessing_hash,
                                    preprocessing_params,
                                    preprocess_to_uint8)
from wb_adapt.features.cache import load_features, save_features


def make_png_bytes(w, h, value=128):
    arr = np.full((h, w, 3), value, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format='PNG')
    return buf.getvalue()


def test_preprocessing_hash_is_stable():
    assert preprocessing_hash() == preprocessing_hash()
    params = preprocessing_params()
    assert params['augmentation'] == 'none'
    assert params['deterministic'] is True
    assert params['resize_shortest_edge'] == 224
    assert params['center_crop'] == 224


def test_preprocess_landscape_image():
    raw = make_png_bytes(100, 60, value=200)
    crop = preprocess_to_uint8(raw)
    assert crop.shape == (224, 224, 3)
    assert crop.dtype == np.uint8
    # Center of a constant image survives resize and crop.
    assert crop[112, 112, 0] > 150


def test_preprocess_portrait_image():
    raw = make_png_bytes(60, 100, value=50)
    crop = preprocess_to_uint8(raw)
    assert crop.shape == (224, 224, 3)


def test_normalize_batch_exact_values():
    arr = np.full((2, 2, 3), 128, dtype=np.uint8)
    out = normalize_batch(arr)
    assert out.shape == (3, 2, 2)
    expected0 = (128.0 / 255.0 - CLIP_MEAN[0]) / CLIP_STD[0]
    assert np.allclose(out[0], expected0, atol=1e-6)


def test_feature_cache_roundtrip(tmp_path):
    ids = ['a', 'b']
    groups = ['0,0', '1,1']
    feats = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    meta = {'model_id': 'openai/clip-vit-base-patch16', 'count': 2,
            'l2_normalized': True}
    path = save_features(tmp_path / 'train.npz', ids, groups,
                         [0, 1], [0, 1], feats, meta)
    payload, loaded_meta = load_features(path)
    assert payload['ids'] == ids
    assert payload['groups'] == groups
    assert payload['y'] == [0, 1]
    assert np.allclose(payload['features'], feats, atol=1e-7)
    assert loaded_meta['count'] == 2
