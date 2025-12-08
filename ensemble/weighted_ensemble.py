"""
Weighted Ensemble Model

Combines model predictions using optimized weights.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .ensemble_model import EnsembleModel


class WeightedEnsemble(EnsembleModel):
    """
    Weighted ensemble that combines predictions using learned weights.

    Weights are optimized to minimize MAE on the validation set.
    """

    def __init__(self,
                 model_names: List[str],
                 weight_method: str = 'optimize',
                 min_std: float = 0.5):
        """
        Initialize weighted ensemble.

        Args:
            model_names: List of model names to include
            weight_method: Method for determining weights
                          'optimize': Minimize MAE on validation set
                          'inverse_mae': Weight by inverse MAE
                          'equal': Equal weights for all models
            min_std: Minimum standard deviation (fallback for uncertainty)
        """
        super().__init__(model_names)
        self.weight_method = weight_method
        self.min_std = min_std
        self.weights: Optional[np.ndarray] = None
        self.model_stds: Optional[np.ndarray] = None  # Per-model uncertainty

    def fit(self,
            predictions: pd.DataFrame,
            actuals: pd.Series) -> 'WeightedEnsemble':
        """
        Fit the weighted ensemble by optimizing weights.

        Args:
            predictions: DataFrame with columns for each model's predictions
            actuals: Series of actual target values

        Returns:
            Self for method chaining
        """
        # Validate inputs
        missing_models = set(self.model_names) - set(predictions.columns)
        if missing_models:
            raise ValueError(f"Missing predictions for models: {missing_models}")

        # Get predictions for specified models
        X = predictions[self.model_names].values
        y = actuals.values

        if self.weight_method == 'equal':
            # Equal weights
            self.weights = np.ones(len(self.model_names)) / len(self.model_names)

        elif self.weight_method == 'inverse_mae':
            # Weight by inverse MAE
            maes = np.array([
                np.mean(np.abs(X[:, i] - y))
                for i in range(X.shape[1])
            ])
            inverse_maes = 1.0 / (maes + 1e-10)
            self.weights = inverse_maes / inverse_maes.sum()

        elif self.weight_method == 'optimize':
            # Optimize weights to minimize MAE
            self.weights = self._optimize_weights(X, y)

        else:
            raise ValueError(f"Unknown weight_method: {self.weight_method}")

        # Estimate per-model standard deviations from residuals
        self.model_stds = np.array([
            np.std(X[:, i] - y)
            for i in range(X.shape[1])
        ])
        # Ensure minimum std
        self.model_stds = np.maximum(self.model_stds, self.min_std)

        self.is_fitted = True

        # Store metadata
        self.metadata = {
            'weight_method': self.weight_method,
            'weights': {
                name: float(weight)
                for name, weight in zip(self.model_names, self.weights)
            },
            'model_stds': {
                name: float(std)
                for name, std in zip(self.model_names, self.model_stds)
            },
            'validation_mae': self.evaluate(predictions, actuals)['mae']
        }

        return self

    def predict(self, predictions: pd.DataFrame) -> np.ndarray:
        """
        Generate weighted ensemble predictions.

        Args:
            predictions: DataFrame with columns for each model's predictions

        Returns:
            Array of weighted ensemble predictions
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

        X = predictions[self.model_names].values
        return X @ self.weights

    def _optimize_weights(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Optimize weights to minimize MAE.

        Args:
            X: Array of shape (n_samples, n_models) with predictions
            y: Array of shape (n_samples,) with actual values

        Returns:
            Optimized weights array
        """
        n_models = X.shape[1]

        def objective(weights):
            """MAE objective function"""
            ensemble_pred = X @ weights
            return np.mean(np.abs(ensemble_pred - y))

        # Constraints: weights sum to 1, all weights >= 0
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
        ]
        bounds = [(0.0, 1.0) for _ in range(n_models)]

        # Initial guess: equal weights
        x0 = np.ones(n_models) / n_models

        # Optimize
        result = minimize(
            objective,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-9}
        )

        if not result.success:
            print(f"Warning: Optimization did not converge. Using equal weights.")
            return x0

        return result.x

    def predict_mean(self, predictions: pd.DataFrame) -> np.ndarray:
        """
        Generate ensemble mean predictions.

        For weighted ensemble, mean is weighted average of model predictions.

        Args:
            predictions: DataFrame with columns for each model's predictions

        Returns:
            Array of mean predictions
        """
        return self.predict(predictions)

    def predict_std(self, predictions: pd.DataFrame) -> np.ndarray:
        """
        Generate ensemble uncertainty using law of total variance.

        Var[ensemble] = E[Var[models]] + Var[E[models]]
                      = Σ w_i * σ_i² + Σ w_i * μ_i² - μ_ensemble²

        Args:
            predictions: DataFrame with columns for each model's predictions

        Returns:
            Array of standard deviation estimates
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

        X = predictions[self.model_names].values  # (n_samples, n_models)
        mu_ensemble = self.predict_mean(predictions)  # (n_samples,)

        # Law of total variance:
        # Var[Y] = E[Var[Y|X]] + Var[E[Y|X]]

        # E[Var[Y|X]]: Expected variance within each model
        # = Σ w_i * σ_i²
        expected_variance_within = np.sum(
            self.weights * (self.model_stds ** 2)
        )

        # Var[E[Y|X]]: Variance of means across models
        # = Σ w_i * μ_i² - μ_ensemble²
        variance_of_means = (
            np.sum(self.weights * (X ** 2), axis=1)  # Σ w_i * μ_i²
            - (mu_ensemble ** 2)  # - (Σ w_i * μ_i)²
        )

        # Handle negative variances (numerical issues)
        variance_of_means = np.maximum(variance_of_means, 0.0)

        # Total variance
        total_variance = expected_variance_within + variance_of_means

        # Ensure minimum variance
        total_variance = np.maximum(total_variance, self.min_std ** 2)

        # Return standard deviation
        return np.sqrt(total_variance)

    def get_weights(self) -> Dict[str, float]:
        """
        Get the learned weights.

        Returns:
            Dictionary mapping model names to weights
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first")

        return {
            name: float(weight)
            for name, weight in zip(self.model_names, self.weights)
        }
