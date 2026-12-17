# Pinned CLIP ViT-B/16 adapter. torch/transformers imports are lazy so
# this module imports on machines without torch; actual loading raises a
# clear error there. The pinned revision is always used, never the
# repository default.

from __future__ import annotations

import numpy as np

from .. import constants


def _load_pil_processor(mid, rev, *, local_files_only=False):
    from transformers import AutoImageProcessor, CLIPProcessor

    extra = {'local_files_only': True} if local_files_only else {}
    # Transformers v5 defaults CLIPProcessor to TorchvisionBackend, whose
    # bicubic kernel differs from PIL by ~0.028 in normalized space. Explicitly
    # request the PIL backend so preprocessing matches preprocess_to_uint8.
    try:
        return AutoImageProcessor.from_pretrained(
            mid, revision=rev, backend='pil', **extra
        )
    except TypeError:
        try:
            return CLIPProcessor.from_pretrained(
                mid, revision=rev, use_fast=False, **extra
            )
        except TypeError:
            return CLIPProcessor.from_pretrained(
                mid, revision=rev, **extra
            )


def load_pinned_clip(model_id=None, revision=None, *, local_files_only=False):
    try:
        from transformers import CLIPModel
    except ImportError as exc:
        raise RuntimeError(
            'transformers and torch are required for CLIP loading; '
            'run this in the Colab GPU environment') from exc
    mid = model_id or constants.MODEL_LOCKED['model_id']
    rev = revision or constants.MODEL_LOCKED['revision']
    extra = {'local_files_only': True} if local_files_only else {}
    try:
        model = CLIPModel.from_pretrained(mid, revision=rev, **extra)
        processor = _load_pil_processor(mid, rev, local_files_only=local_files_only)
    except OSError:
        if not local_files_only:
            raise
        model = CLIPModel.from_pretrained(mid, revision=rev)
        processor = _load_pil_processor(mid, rev)
    model.eval()
    return model, processor


def extract_embeddings(model, normalized_batch, device='cpu'):
    # Returns 512-D L2-normalized embeddings; normalization is explicit.
    import torch
    arr = np.asarray(normalized_batch, dtype=np.float32)
    with torch.no_grad():
        t = torch.from_numpy(arr).to(device)
        emb = model.get_image_features(pixel_values=t)
        if hasattr(emb, 'pooler_output'):
            emb = emb.pooler_output
        emb = torch.nn.functional.normalize(emb, dim=-1)
    return emb.cpu().numpy().astype(np.float32)
