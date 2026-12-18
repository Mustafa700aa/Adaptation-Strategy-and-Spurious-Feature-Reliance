"""Analysis package (Stage 9): hierarchical bootstrap and reporting."""

from .bootstrap import classify_interval_vs_delta, run_hierarchical_bootstrap
from .report import AnalysisError, run_analysis

__all__ = [
    "AnalysisError",
    "classify_interval_vs_delta",
    "run_analysis",
    "run_hierarchical_bootstrap",
]
