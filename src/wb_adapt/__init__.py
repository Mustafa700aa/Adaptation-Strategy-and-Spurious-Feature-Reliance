"""wb_adapt: reproducible implementation of the research project
"Adaptation Under Minority-Group Reduction: A Controlled Study of
Representation Recoverability and Classifier Robustness in CLIP ViT-B/16".

Stage 1 foundation: configuration system, run identities and ledger,
storage safety (atomic writes + verified commit markers), sealed-test
enforcement, and the CLI. The finalized research documents (Phase 1-3,
v1.1) are the authoritative scientific protocol.
"""

__version__ = "0.1.0"

STAGE = 1  # current implementation stage (updated as stages complete)
