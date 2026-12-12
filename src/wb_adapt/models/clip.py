# Pinned CLIP ViT-B/16 adapter. torch/transformers imports are lazy so
# this module imports on machines without torch; actual loading raises a
# clear error there. The pinned revision is always used, never the
# repository default.

from __future__ import annotations

import numpy as np

from .. import constants


def load_pinned_clip(model_id=None, revision=None):
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise RuntimeError(
            'transformers and torch are required for CLIP loading; '
            'run this in the Colab GPU environment') from exc
    mid = model_id or constants.MODEL_LOCKED['model_id']
    rev = revision or constants.MODEL_LOCKED['revision']
    model = CLIPModel.from_pretrained(mid, revision=rev)
    processor = CLIPProcessor.from_pretrained(mid, revision=rev)
    model.eval()
    return model, processor


def extract_embeddings(model, normalized_batch, device='cpu'):
    # Returns 512-D L2-normalized embeddings; normalization is explicit.
    import torch
    arr = np.asarray(normalized_batch, dtype=np.float32)
    with torch.no_grad():
        t = torch.from_numpy(arr).to(device)
        emb = model.get_image_features(pixel_values=t)
        emb = torch.nn.functional.normalize(emb, dim=-1)
    return emb.cpu().numpy().astype(np.float32)
