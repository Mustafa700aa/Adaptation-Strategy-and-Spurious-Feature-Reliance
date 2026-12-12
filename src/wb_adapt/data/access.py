# Stage 3: audited data access wired to the Stage 2 loader. Every split
# request passes through the sealed-test guard first; the test split can
# never reach the loader before the release gate.

from __future__ import annotations

from pathlib import Path

from ..storage.sealed_test import AccessAudit, PreFreezeDataAccess
from . import dataset


class DataAccess:
    def __init__(self, cfg, expected, audit):
        self.cfg = cfg
        self.expected = expected
        self.audit = audit
        self.access = PreFreezeDataAccess(audit)
        self.access.attach_loader(self._load)

    def _load(self, split_enum):
        split = split_enum.value
        path = dataset.local_parquet_path(
            Path(self.cfg.paths['dataset_cache']), split)
        dataset.verify_parquet_sha256(
            path, self.expected['parquet_sha256'][path.name])
        return dataset.load_rows(path, split)

    def load_rows(self, split, purpose):
        return self.access.load_split(split, purpose=purpose)

    def integrity_sha256(self, split, parquet_path):
        return self.access.integrity_sha256(split, parquet_path)
