"""
Base Ensemble Model Interface

Provides abstract base class for all ensemble models with support for
predictive distributions (mean, std, probability).
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import norm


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
        self.calibration_model: Optional[object] = None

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
        Generate ensemble predictions (point estimates).

        Args:
            predictions: DataFrame with columns for each model's predictions
                        Columns should match self.model_names

        Returns:
            Array of ensemble predictions
        """
        pass

    @abstractmethod
    def predict_mean(self, predictions: pd.DataFrame) -> np.ndarray:
        """
        Generate ensemble mean predictions.

        For most ensembles, this will be the same as predict().
        Provided as explicit interface for predictive distributions.

        Args:
            predictions: DataFrame with columns for each model's predictions

        Returns:
            Array of mean predictions
        """
        pass

    @abstractmethod
    def predict_std(self, predictions: pd.DataFrame) -> np.ndarray:
        """
        Generate ensemble uncertainty (standard deviation).

        Args:
            predictions: DataFrame with columns for each model's predictions

        Returns:
            Array of standard deviation estimates
        """
        pass

    def predict_dist(self, predictions: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate full predictive distribution (mean and std).

        Args:
            predictions: DataFrame with columns for each model's predictions

        Returns:
            Tuple of (mean, std) arrays
        """
        return self.predict_mean(predictions), self.predict_std(predictions)

    def predict_probability(self,
                           predictions: pd.DataFrame,
                           threshold: float) -> np.ndarray:
        """
        Compute P(T_max >= threshold) for each prediction.

        Assumes Gaussian predictive distribution: T_max ~ N(mu, sigma^2)

        Args:
            predictions: DataFrame with columns for each model's predictions
            threshold: Temperature threshold for binary event

        Returns:
            Array of probabilities P(T_max >= threshold)
        """
        mu, sigma = self.predict_dist(predictions)

        # Handle cases where sigma is very small
        sigma = np.maximum(sigma, 1e-6)

        # Standardize: z = (threshold - mu) / sigma
        z = (threshold - mu) / sigma

        # P(T >= threshold) = 1 - P(T < threshold) = 1 - Φ(z)
        prob = 1.0 - norm.cdf(z)

        return prob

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

    def fit_calibration(self,
                        predictions: pd.DataFrame,
                        actuals: pd.Series,
                        thresholds: List[float],
                        method: str = 'isotonic') -> 'EnsembleModel':
        """
        Fit probability calibration model.

        Calibration maps raw probabilities to calibrated probabilities that
        better match empirical frequencies.

        Args:
            predictions: DataFrame with columns for each model's predictions
            actuals: Series of actual target values
            thresholds: List of thresholds to calibrate for
            method: Calibration method ('isotonic' or 'platt')

        Returns:
            Self for method chaining
        """
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression

        # Collect all (p_raw, y_event) pairs across all thresholds
        p_raw_all = []
        y_event_all = []

        for threshold in thresholds:
            p_raw = self.predict_probability(predictions, threshold)
            y_event = (actuals.values >= threshold).astype(float)

            p_raw_all.extend(p_raw)
            y_event_all.extend(y_event)

        p_raw_all = np.array(p_raw_all)
        y_event_all = np.array(y_event_all)

        # Fit calibration model
        if method == 'isotonic':
            calibrator = IsotonicRegression(out_of_bounds='clip')
            calibrator.fit(p_raw_all, y_event_all)
        elif method == 'platt':
            calibrator = LogisticRegression()
            calibrator.fit(p_raw_all.reshape(-1, 1), y_event_all)
        else:
            raise ValueError(f"Unknown calibration method: {method}")

        self.calibration_model = calibrator
        self.metadata['calibration_method'] = method
        self.metadata['calibration_n_samples'] = len(p_raw_all)

        return self

    def predict_probability_calibrated(self,
                                       predictions: pd.DataFrame,
                                       threshold: float) -> np.ndarray:
        """
        Compute calibrated P(T_max >= threshold).

        Uses fitted calibration model to adjust raw probabilities.

        Args:
            predictions: DataFrame with columns for each model's predictions
            threshold: Temperature threshold for binary event

        Returns:
            Array of calibrated probabilities
        """
        if self.calibration_model is None:
            raise RuntimeError("Calibration model not fitted. Call fit_calibration() first.")

        # Get raw probabilities
        p_raw = self.predict_probability(predictions, threshold)

        # Apply calibration
        if hasattr(self.calibration_model, 'predict_proba'):
            # Platt scaling (LogisticRegression)
            p_calibrated = self.calibration_model.predict_proba(
                p_raw.reshape(-1, 1)
            )[:, 1]
        else:
            # Isotonic regression
            p_calibrated = self.calibration_model.predict(p_raw)

        return np.clip(p_calibrated, 0.0, 1.0)

    def get_model_info(self) -> Dict:
        """
        Get information about the ensemble model.

        Returns:
            Dictionary with model metadata
        """
        return {
            'model_names': self.model_names,
            'is_fitted': self.is_fitted,
            'has_calibration': self.calibration_model is not None,
            'metadata': self.metadata
        }
