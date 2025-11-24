"""
Training Pipeline

This script orchestrates the entire ML pipeline:
1. Load raw weather data
2. Engineer features
3. Split data chronologically (train/test only)
4. Run TimeSeriesSplit cross-validation to find optimal hyperparameters
5. Train final model on full training set with optimal hyperparameters
6. Evaluate on held-out test set and save results

Usage:
    python train.py --data data/raw_weather_data.csv --model xgboost
"""

import pandas as pd
import numpy as np
import argparse
import os
from datetime import datetime
from typing import Tuple, Dict, List, Any
from itertools import product

from sklearn.model_selection import TimeSeriesSplit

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
        test_start_year: int = 2020
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data chronologically into train/test sets.

        IMPORTANT: Weather data has temporal dependencies, so we can't
        use random splitting. We must split by time.

        Note: No separate validation set - we use TimeSeriesSplit CV instead.

        Args:
            df: DataFrame with 'date' column
            test_start_year: First year of test data (exclusive from training)

        Returns:
            Tuple of (train_df, test_df)
        """
        df['date'] = pd.to_datetime(df['date'])
        df['year'] = df['date'].dt.year

        # Split by year - train includes everything before test_start_year
        train_df = df[df['year'] < test_start_year].copy()
        test_df = df[df['year'] >= test_start_year].copy()

        print("\nData split:")
        print(f"  Train: {len(train_df)} rows (up to {test_start_year - 1})")
        print(f"  Test:  {len(test_df)} rows ({test_start_year} onwards)")

        return train_df, test_df

    def prepare_features(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame]:
        """
        Engineer features for train and test datasets.

        Args:
            train_df: Training data
            test_df: Test data

        Returns:
            Tuple of (X_train, y_train, X_test, y_test, train_features_df)
        """
        print("\n" + "=" * 50)
        print("Feature Engineering")
        print("=" * 50)

        # Fit on training data and transform
        train_features = self.feature_engineer.fit_transform(train_df)

        # Transform test data
        test_features = self.feature_engineer.transform(test_df)

        # Extract feature matrices and target vectors
        X_train, y_train = self.feature_engineer.get_feature_matrix(train_features)
        X_test, y_test = self.feature_engineer.get_feature_matrix(test_features)

        print(f"\nFinal dataset shapes:")
        print(f"  Train: X={X_train.shape}, y={y_train.shape}")
        print(f"  Test:  X={X_test.shape}, y={y_test.shape}")

        return X_train, y_train, X_test, y_test, train_features

    def get_hyperparameter_grid(self) -> Dict[str, List[Any]]:
        """
        Define the hyperparameter search space for XGBoost.

        RANKED BY IMPORTANCE (most → least impactful):

        1. learning_rate (eta) - CRITICAL
           Controls step size. Too high = overfitting, too low = slow/underfit.
           Most sensitive parameter; small changes have large effects.

        2. max_depth - CRITICAL
           Directly controls model complexity. Primary overfitting control.
           Weather data with many features benefits from moderate depth.

        3. n_estimators - HIGH
           Number of trees. Works in tandem with learning_rate.
           Lower learning_rate needs more estimators (and vice versa).

        4. min_child_weight - MEDIUM-HIGH
           Minimum sum of instance weight in a child. Controls overfitting
           by preventing splits on small leaf nodes. Important for noisy data.

        5. subsample - MEDIUM
           Row sampling per tree. Reduces overfitting through randomization.
           Usually 0.7-0.9 works well; rarely needs fine-tuning.

        6. colsample_bytree - MEDIUM
           Column sampling per tree. Similar to subsample but for features.
           Helps when you have many correlated features (common in weather).

        7. gamma - LOW-MEDIUM
           Minimum loss reduction for split. Regularization effect often
           redundant with max_depth. Default 0 works for most cases.

        8. reg_lambda (L2) - LOW
           L2 regularization. XGBoost default=1 is usually fine.
           Rarely moves the needle much unless severe overfitting.

        9. reg_alpha (L1) - LOWEST
           L1 regularization. Promotes sparsity but effect is minimal
           when tree-based regularization (max_depth, gamma) is used.
           Most practitioners leave at 0.

        Returns:
            Dictionary mapping parameter names to lists of values to try
        """
        return {
            # === CRITICAL (always tune) ===
            'learning_rate': [0.01, 0.05, 0.1],   # Most impacthat - step size
            'max_depth': [4, 6, 8],               # Primary complexity control

            # === HIGH IMPORTANCE ===
            'n_estimators': [100, 200, 300],      # Coupled with learning_rate
            'min_child_weight': [1, 3, 5],        # Overfitting control for noisy data

            # === MEDIUM IMPORTANCE (tune if time permits) ===
            'subsample': [0.7, 0.8, 1.0],         # Row sampling
            'colsample_bytree': [0.7, 0.8, 1.0],  # Column sampling

            # === LOW IMPORTANCE (often skip or use defaults) ===
            # 'gamma': [0, 0.1, 0.5],               # Redundant with max_depth
            # 'reg_lambda': [1.0, 2.0, 5.0],        # L2 - default usually fine
            # 'reg_alpha': [0, 0.1, 1.0],           # L1 - minimal effect
            
            # Best hyperparameters (Mean RMSE: 6.5568):
            # learning_rate: 0.05
            # max_depth: 4
            # n_estimators: 300
            # min_child_weight: 3
            # subsample: 0.7
            # colsample_bytree: 1.0
        }

    def run_cross_validation(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        train_features_df: pd.DataFrame,
        n_splits: int = 5,
        param_grid: Dict[str, List[Any]] = None
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Run TimeSeriesSplit cross-validation to find optimal hyperparameters.

        Args:
            X_train: Training features
            y_train: Training target
            train_features_df: Original training dataframe (for date info)
            n_splits: Number of CV folds
            param_grid: Hyperparameter grid (uses default if None)

        Returns:
            Tuple of (best_params, cv_results_df)
        """
        print("\n" + "=" * 70)
        print("CROSS-VALIDATION FOR HYPERPARAMETER TUNING")
        print("=" * 70)

        if param_grid is None:
            param_grid = self.get_hyperparameter_grid()

        # Calculate total combinations
        total_combos = 1
        for values in param_grid.values():
            total_combos *= len(values)
        print(f"\nHyperparameter grid:")
        for param, values in param_grid.items():
            print(f"  {param}: {values}")
        print(f"\nTotal combinations to try: {total_combos}")

        # Setup TimeSeriesSplit
        tscv = TimeSeriesSplit(n_splits=n_splits)

        # Get dates for logging
        dates = train_features_df['date'] if 'date' in train_features_df.columns else None

        # Print CV split info
        print(f"\nTimeSeriesSplit configuration: {n_splits} folds")
        print("-" * 50)
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train)):
            if dates is not None:
                train_start = dates.iloc[train_idx[0]]
                train_end = dates.iloc[train_idx[-1]]
                val_start = dates.iloc[val_idx[0]]
                val_end = dates.iloc[val_idx[-1]]
                print(f"Fold {fold + 1}: Train [{train_start.date()} to {train_end.date()}] "
                      f"({len(train_idx)} samples) → "
                      f"Val [{val_start.date()} to {val_end.date()}] ({len(val_idx)} samples)")
            else:
                print(f"Fold {fold + 1}: Train indices [0:{train_idx[-1]}] ({len(train_idx)} samples) → "
                      f"Val indices [{val_idx[0]}:{val_idx[-1]}] ({len(val_idx)} samples)")
        print("-" * 50)

        # Generate all parameter combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        all_combinations = list(product(*param_values))

        # Store results
        cv_results = []

        print(f"\nStarting cross-validation...")
        print("=" * 70)

        for combo_idx, combo in enumerate(all_combinations):
            params = dict(zip(param_names, combo))

            # Progress update
            print(f"\n[{combo_idx + 1}/{total_combos}] Testing: {params}")

            fold_scores = []

            for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train)):
                X_fold_train = X_train.iloc[train_idx]
                y_fold_train = y_train.iloc[train_idx]
                X_fold_val = X_train.iloc[val_idx]
                y_fold_val = y_train.iloc[val_idx]

                # Create and train model with these params
                model = XGBoostModel(random_state=42, **params)
                model.train(
                    X_fold_train, y_fold_train,
                    X_fold_val, y_fold_val,
                    early_stopping_rounds=20,
                    verbose=False
                )

                # Evaluate on validation fold
                metrics = model.evaluate(X_fold_val, y_fold_val)
                fold_scores.append(metrics['rmse'])

                # Print fold result
                if dates is not None:
                    val_start = dates.iloc[val_idx[0]].date()
                    val_end = dates.iloc[val_idx[-1]].date()
                    print(f"  Fold {fold + 1} ({val_start} to {val_end}): RMSE = {metrics['rmse']:.4f}")
                else:
                    print(f"  Fold {fold + 1}: RMSE = {metrics['rmse']:.4f}")

            # Calculate mean and std across folds
            mean_rmse = np.mean(fold_scores)
            std_rmse = np.std(fold_scores)

            print(f"  → Mean RMSE: {mean_rmse:.4f} (+/- {std_rmse:.4f})")

            # Store result
            result = {
                'mean_rmse': mean_rmse,
                'std_rmse': std_rmse,
                **params
            }
            for fold_idx, score in enumerate(fold_scores):
                result[f'fold_{fold_idx + 1}_rmse'] = score
            cv_results.append(result)

        # Create results DataFrame
        cv_results_df = pd.DataFrame(cv_results)
        cv_results_df = cv_results_df.sort_values('mean_rmse').reset_index(drop=True)

        # Find best parameters
        best_idx = cv_results_df['mean_rmse'].idxmin()
        best_params = {param: cv_results_df.loc[best_idx, param] for param in param_names}
        best_rmse = cv_results_df.loc[best_idx, 'mean_rmse']

        print("\n" + "=" * 70)
        print("CROSS-VALIDATION COMPLETE")
        print("=" * 70)
        print(f"\nBest hyperparameters (Mean RMSE: {best_rmse:.4f}):")
        for param, value in best_params.items():
            print(f"  {param}: {value}")

        return best_params, cv_results_df

    def train_final_model(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        best_params: Dict[str, Any]
    ) -> None:
        """
        Train final model on full training set with optimal hyperparameters.

        Args:
            X_train: Full training features
            y_train: Full training target
            best_params: Optimal hyperparameters from CV
        """
        print("\n" + "=" * 50)
        print("Training Final Model")
        print("=" * 50)
        print("Using optimal hyperparameters on FULL training set")
        print("(No validation set - hyperparameters already tuned via CV)")

        self.model = XGBoostModel(random_state=42, **best_params)

        # Train on full training set (no validation set needed)
        self.model.train(
            X_train, y_train,
            X_val=None, y_val=None,
            verbose=True
        )

    def evaluate_on_test(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict[str, float]:
        """
        Evaluate final model on held-out test set.

        Args:
            X_test: Test features
            y_test: Test target

        Returns:
            Dictionary of test metrics
        """
        print("\n" + "=" * 50)
        print("Final Model Evaluation (Test Set)")
        print("=" * 50)

        test_metrics = self.model.evaluate(X_test, y_test)
        self.model.print_metrics(test_metrics)

        return test_metrics

    def save_results(
        self,
        test_metrics: Dict[str, float],
        cv_results_df: pd.DataFrame,
        best_params: Dict[str, Any]
    ) -> None:
        """
        Save model, CV results, and final metrics to the run directory.

        Args:
            test_metrics: Test set evaluation metrics
            cv_results_df: Cross-validation results
            best_params: Best hyperparameters
        """
        print("\n" + "=" * 50)
        print("Saving Results")
        print("=" * 50)

        # Save model
        model_path = os.path.join(self.run_dir, f"{self.model.model_name}.pkl")
        self.model.save_model(model_path)

        # Save CV results
        cv_results_path = os.path.join(self.run_dir, "cv_results.csv")
        cv_results_df.to_csv(cv_results_path, index=False)
        print(f"CV results saved to: {cv_results_path}")

        # Save best hyperparameters
        best_params_path = os.path.join(self.run_dir, "best_hyperparameters.csv")
        pd.DataFrame([best_params]).to_csv(best_params_path, index=False)
        print(f"Best hyperparameters saved to: {best_params_path}")

        # Save test metrics
        metrics_path = os.path.join(self.run_dir, "test_metrics.csv")
        pd.DataFrame([{'dataset': 'test', **test_metrics}]).to_csv(metrics_path, index=False)
        print(f"Test metrics saved to: {metrics_path}")

        # Save feature importance
        importance_df = self.model.get_feature_importance(top_n=30)
        importance_path = os.path.join(self.run_dir, "feature_importance.csv")
        importance_df.to_csv(importance_path, index=False)
        print(f"Feature importance saved to: {importance_path}")

        # Print top features
        print("\nTop 10 Most Important Features:")
        print(importance_df.head(10).to_string(index=False))

        # Print top 5 hyperparameter combinations
        print("\nTop 5 Hyperparameter Combinations:")
        print(cv_results_df[['mean_rmse', 'std_rmse'] + list(best_params.keys())].head().to_string(index=False))

    def run(
        self,
        model_type: str = "xgboost",
        test_start_year: int = 2020,
        n_cv_splits: int = 5,
        param_grid: Dict[str, List[Any]] = None
    ) -> None:
        """
        Run the entire training pipeline with cross-validation.

        Pipeline steps:
        1. Load and split data chronologically (train/test)
        2. Engineer features
        3. Run TimeSeriesSplit CV to find optimal hyperparameters
        4. Train final model on full training set with best params
        5. Evaluate on test set and save results

        Args:
            model_type: Type of model to train
            test_start_year: First year of test data
            n_cv_splits: Number of cross-validation folds
            param_grid: Custom hyperparameter grid (uses default if None)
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
        print(f"Test year: {test_start_year} onwards")
        print(f"CV folds: {n_cv_splits}")
        print(f"Results directory: {self.run_dir}")
        print("=" * 70)

        # Step 1: Load data
        df = self.load_data()

        # Step 2: Split data chronologically (train/test only)
        train_df, test_df = self.split_data_chronologically(df, test_start_year)

        # Step 3: Engineer features
        X_train, y_train, X_test, y_test, train_features = self.prepare_features(
            train_df, test_df
        )

        # Save feature-engineered dataframe for verification
        features_path = os.path.join(self.run_dir, "engineered_features.csv")
        train_features.to_csv(features_path, index=False)
        print(f"\nFeature-engineered data saved to: {features_path}")

        # Step 4: Run cross-validation to find optimal hyperparameters
        best_params, cv_results_df = self.run_cross_validation(
            X_train, y_train, train_features,
            n_splits=n_cv_splits,
            param_grid=param_grid
        )

        # Step 5: Train final model on full training set
        self.train_final_model(X_train, y_train, best_params)

        # Step 6: Evaluate on test set
        test_metrics = self.evaluate_on_test(X_test, y_test)

        # Step 7: Save all results
        self.save_results(test_metrics, cv_results_df, best_params)

        print("\n" + "=" * 70)
        print("PIPELINE COMPLETE!")
        print(f"All results saved to: {self.run_dir}")
        print("=" * 70)


def main():
    """Main entry point for training script."""
    parser = argparse.ArgumentParser(
        description="Train weather prediction model with cross-validation"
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
        "--test-start-year",
        type=int,
        default=2020,
        help="First year for test data (default: 2020)"
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=5,
        help="Number of cross-validation folds (default: 5)"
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
        test_start_year=args.test_start_year,
        n_cv_splits=args.cv_splits
    )


if __name__ == "__main__":
    main()
