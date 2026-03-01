"""
ml/features/__init__.py — Feature column registry.

Single source of truth for the feature list used in training and inference.
Import FEATURE_COLS and LABEL_COL from here to keep train.py and the API scorer in sync.
"""
from ml.train import FEATURE_COLS, LABEL_COL, ID_COL, TIME_COL

__all__ = ["FEATURE_COLS", "LABEL_COL", "ID_COL", "TIME_COL"]
