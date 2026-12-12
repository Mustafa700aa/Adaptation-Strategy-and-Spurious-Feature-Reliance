# Deterministic pinned CLIP preprocessing (Phase 3 Section 2.3).
# Resize shortest edge to 224 (bicubic), center crop 224x224, cache
# uint8 crops; pinned CLIP mean/std normalization is applied when
# forming batches. No augmentation of any kind. The preprocessing hash
# covers every parameter that defines the transformation.

from __future__ import annotations

import hashlib
import io
import json

import numpy as np
from PIL import Image

IMAGE_SIZE = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def preprocessing_params():
    return {
        'resize_shortest_edge': IMAGE_SIZE,
        'center_crop': IMAGE_SIZE,
        'resample': 3,  # bicubic
        'image_mean': list(CLIP_MEAN),
        'image_std': list(CLIP_STD),
        'augmentation': 'none',
        'deterministic': True,
    }


def preprocessing_hash():
    payload = json.dumps(preprocessing_params(), sort_keys=True)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def preprocess_to_uint8(image_bytes):
    # Decode, resize shortest edge to 224 (bicubic, floor rounding like
    # HF image utils), center crop to 224x224; return HxWx3 uint8 RGB.
    with Image.open(io.BytesIO(image_bytes)) as im:
        im = im.convert('RGB')
        w, h = im.size
        if w <= h:
            new_w = IMAGE_SIZE
            new_h = int(IMAGE_SIZE * h / w)
        else:
            new_h = IMAGE_SIZE
            new_w = int(IMAGE_SIZE * w / h)
        new_w = max(new_w, IMAGE_SIZE)
        new_h = max(new_h, IMAGE_SIZE)
        im = im.resize((new_w, new_h), Image.Resampling.BICUBIC)
        left = int((new_w - IMAGE_SIZE) / 2)
        top = int((new_h - IMAGE_SIZE) / 2)
        im = im.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
        return np.asarray(im, dtype=np.uint8)


def normalize_batch(uint8_array):
    # HxWx3 uint8 -> (3, 224, 224) float32, normalized with pinned
    # CLIP mean/std.
    x = uint8_array.astype(np.float32) / 255.0
    mean = np.asarray(CLIP_MEAN, dtype=np.float32)
    std = np.asarray(CLIP_STD, dtype=np.float32)
    x = (x - mean) / std
    return np.transpose(x, (2, 0, 1)).copy()
