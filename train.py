"""
Training Pipeline

This script orchestrates the entire ML pipeline:
1. Load raw weather data
2. Engineer features
3. Split data chronologically
4. Train model
5. Evaluate and save results

Usage:
    python train.py --data data/raw_weather_data.csv --model xgboost
"""

import pandas as pd
import numpy as np
import argparse
import os
from datetime import datetime
from typing import Tuple

from feature_engineering import FeatureEngineer
from models.xgboost_model import XGBoostModel


class WeatherPredictionPipeline:
    """
    End-to-end pipeline for weather prediction.

    This class manages the entire workflow from data loading to model evaluation.
    """

    def __init__(
        self,
        data_path: str,
        target_column: str = "TMAX",
        output_dir: str = "results"
    ):
        """
        Initialize the training pipeline.

        Args:
            data_path: Path to raw weather data CSV
            target_column: Column to predict (default: 'TMAX')
            output_dir: Directory to save outputs (models, results)
        """
        self.data_path = data_path
        self.target_column = target_column
        self.output_dir = output_dir
        self.run_dir = None  # Will be set when run() is called
        self.run_timestamp = None

        # Initialize components
        self.feature_engineer = FeatureEngineer(target_column=target_column)
        self.model = None

    def load_data(self) -> pd.DataFrame:
        """
        Load raw weather data from CSV.

        Returns:
            DataFrame with raw weather data
        """
        print(f"Loading data from: {self.data_path}")
        df = pd.read_csv(self.data_path)
        print(f"Loaded {len(df)} rows")
        return df

    def split_data_chronologically(
        self,
        df: pd.DataFrame,
        train_end_year: int = 2018,
        val_end_year: int = 2019
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data chronologically into train/val/test sets.

        IMPORTANT: Weather data has temporal dependencies, so we can't
        use random splitting. We must split by time.

        Args:
            df: DataFrame with 'date' column
            train_end_year: Last year of training data (inclusive)
            val_end_year: Last year of validation data (inclusive)

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        df['date'] = pd.to_datetime(df['date'])
        df['year'] = df['date'].dt.year

        # Split by year
        train_df = df[df['year'] <= train_end_year].copy()
        val_df = df[
            (df['year'] > train_end_year) & (df['year'] <= val_end_year)
        ].copy()
        test_df = df[df['year'] > val_end_year].copy()

        print("\nData split:")
        print(f"  Train: {len(train_df)} rows (up to {train_end_year})")
        print(f"  Val:   {len(val_df)} rows ({train_end_year + 1} to {val_end_year})")
        print(f"  Test:  {len(test_df)} rows (after {val_end_year})")

        return train_df, val_df, test_df

    def prepare_features(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame
    ) -> Tuple:
        """
        Engineer features for all datasets.

        Args:
            train_df: Training data
            val_df: Validation data
            test_df: Test data

        Returns:
            Tuple of (X_train, y_train, X_val, y_val, X_test, y_test, train_features)
        """
        print("\n" + "=" * 50)
        print("Feature Engineering")
        print("=" * 50)

        # Fit on training data and transform
        train_features = self.feature_engineer.fit_transform(train_df)

        # Transform validation and test data
        val_features = self.feature_engineer.transform(val_df)
        test_features = self.feature_engineer.transform(test_df)

        # Extract feature matrices and target vectors
        X_train, y_train = self.feature_engineer.get_feature_matrix(train_features)
        X_val, y_val = self.feature_engineer.get_feature_matrix(val_features)
        X_test, y_test = self.feature_engineer.get_feature_matrix(test_features)

        print(f"\nFinal dataset shapes:")
        print(f"  Train: X={X_train.shape}, y={y_train.shape}")
        print(f"  Val:   X={X_val.shape}, y={y_val.shape}")
        print(f"  Test:  X={X_test.shape}, y={y_test.shape}")

        return X_train, y_train, X_val, y_val, X_test, y_test, train_features

    def train_model(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        model_type: str = "xgboost"
    ) -> None:
        """
        Train the specified model.

        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            model_type: Type of model to train (default: 'xgboost')
        """
        print("\n" + "=" * 50)
        print("Model Training")
        print("=" * 50)

        # Initialize model based on type
        if model_type.lower() == "xgboost":
            self.model = XGBoostModel(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.05,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # Train model
        self.model.train(
            X_train, y_train,
            X_val, y_val,
            early_stopping_rounds=20,
            verbose=True
        )

    def evaluate_model(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> dict:
        """
        Evaluate model on validation and test sets.

        Args:
            X_val: Validation features
            y_val: Validation target
            X_test: Test features
            y_test: Test target

        Returns:
            Dictionary with validation and test metrics
        """
        print("\n" + "=" * 50)
        print("Model Evaluation")
        print("=" * 50)

        # Evaluate on validation set
        print("\nValidation Set:")
        val_metrics = self.model.evaluate(X_val, y_val)
        self.model.print_metrics(val_metrics)

        # Evaluate on test set
        print("\nTest Set:")
        test_metrics = self.model.evaluate(X_test, y_test)
        self.model.print_metrics(test_metrics)

        return {
            'validation': val_metrics,
            'test': test_metrics
        }

    def save_results(self, metrics: dict) -> None:
        """
        Save model, feature importance, and metrics to the run directory.

        Args:
            metrics: Dictionary of evaluation metrics
        """
        print("\n" + "=" * 50)
        print("Saving Results")
        print("=" * 50)

        # Save model
        model_path = os.path.join(
            self.run_dir,
            f"{self.model.model_name}.pkl"
        )
        self.model.save_model(model_path)

        # Save feature importance
        importance_df = self.model.get_feature_importance(top_n=30)
        importance_path = os.path.join(
            self.run_dir,
            "feature_importance.csv"
        )
        importance_df.to_csv(importance_path, index=False)
        print(f"Feature importance saved to: {importance_path}")

        # Save metrics
        metrics_path = os.path.join(
            self.run_dir,
            "metrics.csv"
        )
        metrics_df = pd.DataFrame([
            {'dataset': 'validation', **metrics['validation']},
            {'dataset': 'test', **metrics['test']}
        ])
        metrics_df.to_csv(metrics_path, index=False)
        print(f"Metrics saved to: {metrics_path}")

        # Print top features
        print("\nTop 10 Most Important Features:")
        print(importance_df.head(10).to_string(index=False))

    def run(
        self,
        model_type: str = "xgboost",
        train_end_year: int = 2018,
        val_end_year: int = 2019
    ) -> None:
        """
        Run the entire training pipeline.

        Args:
            model_type: Type of model to train
            train_end_year: Last year of training data
            val_end_year: Last year of validation data
        """
        # Create timestamped run directory
        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(self.output_dir, self.run_timestamp)
        os.makedirs(self.run_dir, exist_ok=True)

        print("\n" + "=" * 70)
        print("WEATHER PREDICTION TRAINING PIPELINE")
        print("=" * 70)
        print(f"Target: {self.target_column}")
        print(f"Model: {model_type}")
        print(f"Results directory: {self.run_dir}")
        print("=" * 70)

        # Load data
        df = self.load_data()

        # Split data chronologically
        train_df, val_df, test_df = self.split_data_chronologically(
            df, train_end_year, val_end_year
        )

        # Engineer features and save feature-engineered data
        X_train, y_train, X_val, y_val, X_test, y_test, train_features = self.prepare_features(
            train_df, val_df, test_df
        )

        # Save feature-engineered dataframe for verification
        features_path = os.path.join(self.run_dir, "engineered_features.csv")
        train_features.to_csv(features_path, index=False)
        print(f"\nFeature-engineered data saved to: {features_path}")

        # Train model
        self.train_model(X_train, y_train, X_val, y_val, model_type)

        # Evaluate
        metrics = self.evaluate_model(X_val, y_val, X_test, y_test)

        # Save results
        self.save_results(metrics)

        print("\n" + "=" * 70)
        print("PIPELINE COMPLETE!")
        print(f"All results saved to: {self.run_dir}")
        print("=" * 70)


def main():
    """Main entry point for training script."""
    parser = argparse.ArgumentParser(
        description="Train weather prediction model"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/raw_weather_data.csv",
        help="Path to raw weather data CSV"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="xgboost",
        choices=["xgboost"],
        help="Model type to train (default: xgboost)"
    )
    parser.add_argument(
        "--target",
        type=str,
        default="TMAX",
        help="Target column to predict (default: TMAX)"
    )
    parser.add_argument(
        "--train-end-year",
        type=int,
        default=2018,
        help="Last year for training data (default: 2018)"
    )
    parser.add_argument(
        "--val-end-year",
        type=int,
        default=2019,
        help="Last year for validation data (default: 2019)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save outputs (default: results)"
    )

    args = parser.parse_args()

    # Create and run pipeline
    pipeline = WeatherPredictionPipeline(
        data_path=args.data,
        target_column=args.target,
        output_dir=args.output_dir
    )

    pipeline.run(
        model_type=args.model,
        train_end_year=args.train_end_year,
        val_end_year=args.val_end_year
    )


if __name__ == "__main__":
    main()
