"""
Base Model Interface

This abstract base class defines the interface that all weather prediction models must implement.
This allows easy swapping between different model types (XGBoost, Random Forest, LSTM, etc.)
while keeping the training pipeline consistent.
"""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import pickle
import os


class BaseModel(ABC):
    """
    Abstract base class for all weather prediction models.

    Any new model implementation should inherit from this class and implement
    all abstract methods.
    """

    def __init__(self, model_name: str):
        """
        Initialize the base model.

        Args:
            model_name: Name identifier for this model
        """
        self.model_name = model_name
        self.model = None
        self.is_trained = False
        self.feature_names = None

    @abstractmethod
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> None:
        """
        Train the model on training data.

        Args:
            X_train: Training features
            y_train: Training target values
            **kwargs: Additional model-specific parameters
        """
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data.

        Args:
            X: Feature matrix

        Returns:
            Array of predictions
        """
        pass

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict[str, float]:
        """
        Evaluate model performance on test data.

        Args:
            X_test: Test features
            y_test: True test target values

        Returns:
            Dictionary of evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")

        # Make predictions
        y_pred = self.predict(X_test)

        # Calculate metrics
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        # Mean absolute percentage error
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

        metrics = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mape': mape
        }

        return metrics

    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to disk.

        Args:
            filepath: Path where model should be saved
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Save model object
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'model_name': self.model_name,
                'feature_names': self.feature_names
            }, f)

        print(f"Model saved to: {filepath}")

    def load_model(self, filepath: str) -> None:
        """
        Load a trained model from disk.

        Args:
            filepath: Path to saved model file
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")

        with open(filepath, 'rb') as f:
            saved_data = pickle.load(f)

        self.model = saved_data['model']
        self.model_name = saved_data['model_name']
        self.feature_names = saved_data['feature_names']
        self.is_trained = True

        print(f"Model loaded from: {filepath}")

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """
        Get feature importance scores (if supported by the model).

        Returns:
            DataFrame with feature names and importance scores,
            or None if model doesn't support feature importance
        """
        # Default implementation returns None
        # Override this in specific model classes that support feature importance
        return None

    def print_metrics(self, metrics: Dict[str, float]) -> None:
        """
        Pretty print evaluation metrics.

        Args:
            metrics: Dictionary of metric names and values
        """
        print("\n" + "=" * 50)
        print(f"Model Evaluation: {self.model_name}")
        print("=" * 50)
        for metric_name, value in metrics.items():
            print(f"{metric_name.upper():10s}: {value:.4f}")
        print("=" * 50)
