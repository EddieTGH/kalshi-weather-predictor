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
                 weight_method: str = 'optimize'):
        """
        Initialize weighted ensemble.

        Args:
            model_names: List of model names to include
            weight_method: Method for determining weights
                          'optimize': Minimize MAE on validation set
                          'inverse_mae': Weight by inverse MAE
                          'equal': Equal weights for all models
        """
        super().__init__(model_names)
        self.weight_method = weight_method
        self.weights: Optional[np.ndarray] = None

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

        self.is_fitted = True

        # Store metadata
        self.metadata = {
            'weight_method': self.weight_method,
            'weights': {
                name: float(weight)
                for name, weight in zip(self.model_names, self.weights)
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
