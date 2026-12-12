# predictions/

Saved predictions per selected checkpoint and evaluation split, written
from Stages 4–9. Contents are excluded from Git and persisted to Google
Drive through verified commit markers.

Before protocol freeze, only validation-split predictions may exist.
Test-set predictions are produced exactly once, after the protocol-freeze
gate is satisfied (see `src/wb_adapt/storage/release_gate.py`).

Every prediction file must be traceable to a run manifest, a checkpoint
hash, and a configuration hash.
