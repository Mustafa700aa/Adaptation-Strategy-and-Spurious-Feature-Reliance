# wb_adapt: reproducible implementation of the research project
# Adaptation Under Minority-Group Reduction: A Controlled Study of
# Representation Recoverability and Classifier Robustness in CLIP
# ViT-B/16 (Waterbirds benchmark).
# Stages 1-9 complete: config, ledger, sealed-test isolation, dataset
# verification/splits/subsets, frozen-CLIP pilot, LP/LoRA/Full-FT training
# engine, LR tuning, core & sensitivity grids, DFR/s-DFR/drift diagnostics,
# protocol freeze, one-time sealed test evaluation, and hierarchical bootstrap
# analysis & reporting.

__version__ = '0.1.0'
STAGE = 9  # current implementation stage
