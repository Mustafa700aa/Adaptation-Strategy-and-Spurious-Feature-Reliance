# wb_adapt: reproducible implementation of the research project
# Adaptation Under Minority-Group Reduction: A Controlled Study of
# Representation Recoverability and Classifier Robustness in CLIP
# ViT-B/16 (Waterbirds benchmark).
# Stage 5 adds learning-rate tuning at level 100% (seeds 4701/4702),
# (TDWA+WGA)/2 selection with smaller-LR tie-breaking, and LR freezing.

__version__ = '0.1.0'
STAGE = 5  # current implementation stage
