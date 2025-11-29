"""
Stacking Ensemble Model

Uses a meta-learner to combine base model predictions.
"""

from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.base import BaseEstimator

from .ensemble_model import EnsembleModel


class StackingEnsemble(EnsembleModel):
    """
    Stacking ensemble that uses a meta-learner to combine predictions.

    The meta-learner is trained on the base model predictions to learn
    the optimal combination strategy.
    """

    def __init__(self,
                 model_names: List[str],
                 meta_learner: Optional[BaseEstimator] = None,
                 use_original_features: bool = False,
                 min_std: float = 0.5):
        """
        Initialize stacking ensemble.

        Args:
            model_names: List of model names to include
            meta_learner: Sklearn-compatible model for meta-learning
                         If None, uses Ridge regression
            use_original_features: If True, also pass original features
                                   to meta-learner (not just predictions)
            min_std: Minimum standard deviation (fallback for uncertainty)
        """
        super().__init__(model_names)
        self.meta_learner = meta_learner if meta_learner is not None else Ridge(alpha=1.0)
        self.use_original_features = use_original_features
        self.min_std = min_std
        self.residual_std: Optional[float] = None

    def fit(self,
            predictions: pd.DataFrame,
            actuals: pd.Series,
            original_features: Optional[pd.DataFrame] = None) -> 'StackingEnsemble':
        """
        Fit the stacking ensemble.

        Args:
            predictions: DataFrame with columns for each model's predictions
            actuals: Series of actual target values
            original_features: Optional DataFrame with original features
                              (only used if use_original_features=True)

        Returns:
            Self for method chaining
        """
        # Validate inputs
        missing_models = set(self.model_names) - set(predictions.columns)
        if missing_models:
            raise ValueError(f"Missing predictions for models: {missing_models}")

        if self.use_original_features and original_features is None:
            raise ValueError("original_features required when use_original_features=True")

        # Prepare meta-features
        X_meta = self._prepare_meta_features(predictions, original_features)
        y = actuals.values

        # Train meta-learner
        self.meta_learner.fit(X_meta, y)

        # Estimate uncertainty from meta-learner residuals
        y_pred = self.meta_learner.predict(X_meta)
        residuals = y - y_pred
        self.residual_std = max(np.std(residuals), self.min_std)

        self.is_fitted = True

        # Store metadata
        self.metadata = {
            'meta_learner': str(type(self.meta_learner).__name__),
            'use_original_features': self.use_original_features,
            'n_meta_features': X_meta.shape[1],
            'residual_std': float(self.residual_std),
            'validation_mae': self.evaluate(predictions, actuals, original_features)['mae']
        }

        return self

    def predict(self,
                predictions: pd.DataFrame,
                original_features: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Generate stacking ensemble predictions.

        Args:
            predictions: DataFrame with columns for each model's predictions
            original_features: Optional DataFrame with original features

        Returns:
            Array of ensemble predictions
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

        if self.use_original_features and original_features is None:
            raise ValueError("original_features required when use_original_features=True")

        # Prepare meta-features
        X_meta = self._prepare_meta_features(predictions, original_features)

        # Predict using meta-learner
        return self.meta_learner.predict(X_meta)

    def evaluate(self,
                 predictions: pd.DataFrame,
                 actuals: pd.Series,
                 original_features: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """
        Evaluate ensemble performance.

        Args:
            predictions: DataFrame with columns for each model's predictions
            actuals: Series of actual target values
            original_features: Optional DataFrame with original features

        Returns:
            Dictionary of evaluation metrics
        """
        ensemble_preds = self.predict(predictions, original_features)
        mae = np.mean(np.abs(ensemble_preds - actuals))
        rmse = np.sqrt(np.mean((ensemble_preds - actuals) ** 2))

        return {
            'mae': mae,
            'rmse': rmse,
            'n_samples': len(actuals)
        }

    def _prepare_meta_features(self,
                                predictions: pd.DataFrame,
                                original_features: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Prepare meta-features for the meta-learner.

        Args:
            predictions: DataFrame with model predictions
            original_features: Optional DataFrame with original features

        Returns:
            Array of meta-features
        """
        # Start with base model predictions
        X_meta = predictions[self.model_names].values

        # Optionally add original features
        if self.use_original_features and original_features is not None:
            X_meta = np.hstack([X_meta, original_features.values])

        return X_meta

    def predict_mean(self,
                     predictions: pd.DataFrame,
                     original_features: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Generate ensemble mean predictions.

        For stacking, this is the meta-learner's prediction.

        Args:
            predictions: DataFrame with columns for each model's predictions
            original_features: Optional DataFrame with original features

        Returns:
            Array of mean predictions
        """
        return self.predict(predictions, original_features)

    def predict_std(self,
                    predictions: pd.DataFrame,
                    original_features: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Generate ensemble uncertainty.

        For stacking, uncertainty is estimated from meta-learner residuals
        during training. Returns constant std for all predictions.

        Args:
            predictions: DataFrame with columns for each model's predictions
            original_features: Optional DataFrame with original features

        Returns:
            Array of standard deviation estimates (constant value)
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

        # Return constant std based on training residuals
        n_samples = len(predictions)
        return np.full(n_samples, self.residual_std)

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """
        Get feature importance from meta-learner if available.

        Returns:
            Dictionary mapping features to importance scores, or None
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first")

        # For linear models, use coefficients as importance
        if hasattr(self.meta_learner, 'coef_'):
            importance = np.abs(self.meta_learner.coef_)
            feature_names = self.model_names.copy()

            return {
                name: float(imp)
                for name, imp in zip(feature_names, importance)
            }

        # For tree models, use feature_importances_
        elif hasattr(self.meta_learner, 'feature_importances_'):
            importance = self.meta_learner.feature_importances_
            feature_names = self.model_names.copy()

            return {
                name: float(imp)
                for name, imp in zip(feature_names, importance)
            }

        return None
