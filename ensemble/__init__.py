"""
Ensemble Models for Temperature Prediction

This module provides ensemble methods to combine predictions from multiple
base models (XGBoost, Transformer) to achieve better accuracy and robustness.
"""

from .ensemble_model import EnsembleModel
from .weighted_ensemble import WeightedEnsemble
from .stacking_ensemble import StackingEnsemble

__all__ = [
    'EnsembleModel',
    'WeightedEnsemble',
    'StackingEnsemble',
]
