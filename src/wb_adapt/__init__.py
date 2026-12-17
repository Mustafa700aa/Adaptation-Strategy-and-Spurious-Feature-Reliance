# wb_adapt: reproducible implementation of the research project
# Adaptation Under Minority-Group Reduction: A Controlled Study of
# Representation Recoverability and Classifier Robustness in CLIP
# ViT-B/16 (Waterbirds benchmark).
# Stage 4 adds the training engine (LP, LoRA-4/16/64, Full FT), Rule-A/B
# checkpoint selection with deduplication, atomic epoch-boundary resume,
# arm parameter/LoRA gates, and validated run-manifest generation.

__version__ = '0.1.0'
STAGE = 4  # current implementation stage
