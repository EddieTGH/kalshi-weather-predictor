"""
Base Ensemble Model Interface

Provides abstract base class for all ensemble models.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


class EnsembleModel(ABC):
    """
    Abstract base class for ensemble models.

    All ensemble implementations should inherit from this class and implement
    the required methods.
    """

    def __init__(self, model_names: List[str]):
        """
        Initialize ensemble model.

        Args:
            model_names: List of model names to include in ensemble
        """
        self.model_names = model_names
        self.is_fitted = False
        self.metadata: Dict = {}

    @abstractmethod
    def fit(self,
            predictions: pd.DataFrame,
            actuals: pd.Series) -> 'EnsembleModel':
        """
        Fit the ensemble model.

        Args:
            predictions: DataFrame with columns for each model's predictions
                        Columns should match self.model_names
            actuals: Series of actual target values

        Returns:
            Self for method chaining
        """
        pass

    @abstractmethod
    def predict(self, predictions: pd.DataFrame) -> np.ndarray:
        """
        Generate ensemble predictions.

        Args:
            predictions: DataFrame with columns for each model's predictions
                        Columns should match self.model_names

        Returns:
            Array of ensemble predictions
        """
        pass

    def evaluate(self,
                 predictions: pd.DataFrame,
                 actuals: pd.Series) -> Dict[str, float]:
        """
        Evaluate ensemble performance.

        Args:
            predictions: DataFrame with columns for each model's predictions
            actuals: Series of actual target values

        Returns:
            Dictionary of evaluation metrics
        """
        ensemble_preds = self.predict(predictions)
        mae = np.mean(np.abs(ensemble_preds - actuals))
        rmse = np.sqrt(np.mean((ensemble_preds - actuals) ** 2))

        return {
            'mae': mae,
            'rmse': rmse,
            'n_samples': len(actuals)
        }

    def get_model_info(self) -> Dict:
        """
        Get information about the ensemble model.

        Returns:
            Dictionary with model metadata
        """
        return {
            'model_names': self.model_names,
            'is_fitted': self.is_fitted,
            'metadata': self.metadata
        }
