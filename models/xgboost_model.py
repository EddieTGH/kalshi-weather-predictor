"""
XGBoost Model Implementation

Gradient boosting model for weather prediction using XGBoost.
Inherits from BaseModel and implements XGBoost-specific functionality.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
from .base_model import BaseModel

try:
    import xgboost as xgb
except ImportError:
    raise ImportError(
        "XGBoost not installed. Install with: pip install xgboost"
    )


class XGBoostModel(BaseModel):
    """
    XGBoost implementation for temperature prediction.

    XGBoost is a gradient boosting algorithm that's excellent for
    tabular data and handles non-linear relationships well.
    """

    def __init__(
        self,
        model_name: str = "XGBoost",
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        random_state: int = 42,
        **kwargs
    ):
        """
        Initialize XGBoost model with hyperparameters.

        Args:
            model_name: Name identifier for this model
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Step size shrinkage (eta)
            random_state: Random seed for reproducibility
            **kwargs: Additional XGBoost parameters
        """
        super().__init__(model_name)

        # Store hyperparameters
        self.params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'random_state': random_state,
            'objective': 'reg:squarederror',  # Regression task
            'tree_method': 'hist',  # Faster histogram-based algorithm
            **kwargs
        }

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        early_stopping_rounds: int = 10,
        verbose: bool = True
    ) -> None:
        """
        Train the XGBoost model.

        Args:
            X_train: Training features
            y_train: Training target values
            X_val: Validation features (optional, for early stopping)
            y_val: Validation target values (optional, for early stopping)
            early_stopping_rounds: Stop if no improvement after N rounds
            verbose: Print training progress
        """
        print(f"\nTraining {self.model_name}...")

        # Store feature names
        self.feature_names = X_train.columns.tolist()

        # Train with optional validation set for early stopping
        if X_val is not None and y_val is not None:
            # Modern XGBoost API: early_stopping_rounds in constructor
            self.model = xgb.XGBRegressor(
                **self.params,
                early_stopping_rounds=early_stopping_rounds
            )

            eval_set = [(X_train, y_train), (X_val, y_val)]

            self.model.fit(
                X_train, y_train,
                eval_set=eval_set,
                verbose=verbose
            )

            print(f"Best iteration: {self.model.best_iteration}")
            print(f"Best score: {self.model.best_score:.4f}")
        else:
            # No early stopping - just train
            self.model = xgb.XGBRegressor(**self.params)
            self.model.fit(X_train, y_train, verbose=verbose)

        self.is_trained = True
        print(f"\n{self.model_name} training complete!")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the trained model.

        Args:
            X: Feature matrix

        Returns:
            Array of predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")

        # Ensure features are in the same order as training
        X_ordered = X[self.feature_names]

        return self.model.predict(X_ordered)

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance scores from the trained model.

        Args:
            top_n: Number of top features to return (default: 20)

        Returns:
            DataFrame with feature names and importance scores
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")

        # Get importance scores
        importance_scores = self.model.feature_importances_

        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance_scores
        })

        # Sort by importance
        importance_df = importance_df.sort_values(
            'importance',
            ascending=False
        ).reset_index(drop=True)

        # Return top N
        return importance_df.head(top_n)

    def plot_feature_importance(self, top_n: int = 20, figsize: tuple = (10, 8)) -> None:
        """
        Plot feature importance as a bar chart.

        Args:
            top_n: Number of top features to plot
            figsize: Figure size (width, height)
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed. Install with: pip install matplotlib")
            return

        importance_df = self.get_feature_importance(top_n=top_n)

        plt.figure(figsize=figsize)
        plt.barh(importance_df['feature'], importance_df['importance'])
        plt.xlabel('Importance Score')
        plt.ylabel('Feature')
        plt.title(f'Top {top_n} Feature Importances - {self.model_name}')
        plt.gca().invert_yaxis()  # Highest importance at top
        plt.tight_layout()
        plt.show()

    def get_hyperparameters(self) -> Dict[str, Any]:
        """
        Get the model's hyperparameters.

        Returns:
            Dictionary of hyperparameter names and values
        """
        return self.params.copy()


# Example usage
if __name__ == "__main__":
    # This is just an example - won't work without actual data
    print("XGBoost Model Example")
    print("=" * 50)

    # Create model with custom hyperparameters
    model = XGBoostModel(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.05
    )

    print(f"Model: {model.model_name}")
    print(f"Hyperparameters: {model.get_hyperparameters()}")
