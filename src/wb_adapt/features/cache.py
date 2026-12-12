# Frozen-feature cache: compressed npz plus a JSON metadata sidecar.
 # IDs, groups, labels, and features are stored together; the metadata
# records the model/processor revisions and preprocessing hash.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ..storage.atomic import atomic_write_json


def save_features(path, ids, groups, ys, aa, features, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ids=np.array(ids), groups=np.array(groups),
                        y=np.array(ys), a=np.array(aa),
                        features=np.asarray(features, dtype=np.float32))
    meta_path = path.with_name(path.stem + '.meta.json')
    atomic_write_json(meta_path, metadata)
    return path


def load_features(path):
    path = Path(path)
    with np.load(path) as data:
        payload = {
            'ids': [str(x) for x in data['ids'].tolist()],
            'groups': [str(x) for x in data['groups'].tolist()],
            'y': [int(x) for x in data['y'].tolist()],
            'a': [int(x) for x in data['a'].tolist()],
            'features': data['features'],
        }
    meta_path = path.with_name(path.stem + '.meta.json')
    with meta_path.open('r', encoding='utf-8') as fh:
        metadata = json.load(fh)
    return payload, metadata
