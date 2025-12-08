"""
Hyperparameter Tuning for Temporal Transformer

Performs systematic hyperparameter search with experiment tracking.
Tests different combinations and logs all results for analysis.

Features:
- Grid search or random search
- Experiment tracking with MLflow-style logging
- Automatic result comparison
- Resume from previous experiments
"""
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from itertools import product
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from models.transformer_model import WeatherTransformerModel
from prepare_transformer_data import TransformerDataPrep


class ExperimentTracker:
    """
    Tracks hyperparameter experiments and results.
    """

    def __init__(self, experiments_dir='experiments'):
        """
        Initialize experiment tracker.

        Args:
            experiments_dir: Directory to save experiment results
        """
        self.experiments_dir = experiments_dir
        os.makedirs(experiments_dir, exist_ok=True)

        self.results_file = os.path.join(experiments_dir, 'all_experiments.csv')
        self.config_file = os.path.join(experiments_dir, 'experiment_configs.json')

        # Load existing results
        if os.path.exists(self.results_file):
            self.results_df = pd.read_csv(self.results_file)
        else:
            self.results_df = pd.DataFrame()

        # Load existing configs
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    self.configs = json.load(f)
            except json.JSONDecodeError as e:
                print(f"⚠ Warning: Corrupted config file, creating backup and starting fresh")
                # Backup the corrupted file
                backup_file = self.config_file + '.backup'
                os.rename(self.config_file, backup_file)
                print(f"  Backed up to: {backup_file}")
                self.configs = {}
        else:
            self.configs = {}

    def _convert_to_native_types(self, obj):
        """Convert numpy types to native Python types for JSON serialization."""
        if isinstance(obj, dict):
            return {k: self._convert_to_native_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_native_types(item) for item in obj]
        elif isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif pd.isna(obj):
            return None
        else:
            return obj

    def log_experiment(self, config, metrics, model_path=None):
        """
        Log an experiment with its config and results.

        Args:
            config: Dictionary of hyperparameters
            metrics: Dictionary of performance metrics
            model_path: Path to saved model (optional)

        Returns:
            experiment_id: Unique ID for this experiment
        """
        # Create experiment ID
        experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Convert to native types for JSON serialization
        config = self._convert_to_native_types(config)
        metrics = self._convert_to_native_types(metrics)

        # Combine config and metrics
        result = {
            'experiment_id': experiment_id,
            'timestamp': datetime.now().isoformat(),
            **config,
            **metrics
        }

        if model_path:
            result['model_path'] = model_path

        # Add to results dataframe
        new_row = pd.DataFrame([result])
        self.results_df = pd.concat([self.results_df, new_row], ignore_index=True)

        # Save results
        self.results_df.to_csv(self.results_file, index=False)

        # Save config
        self.configs[experiment_id] = {
            'config': config,
            'metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }

        with open(self.config_file, 'w') as f:
            json.dump(self.configs, f, indent=2)

        print(f"\n✓ Experiment {experiment_id} logged")

        return experiment_id

    def get_best_experiment(self, metric='mae', minimize=True):
        """
        Get the best experiment based on a metric.

        Args:
            metric: Metric to optimize (e.g., 'mae', 'rmse')
            minimize: True to minimize metric, False to maximize

        Returns:
            Dictionary with best experiment info
        """
        if self.results_df.empty:
            return None

        if minimize:
            best_idx = self.results_df[metric].idxmin()
        else:
            best_idx = self.results_df[metric].idxmax()

        best_row = self.results_df.iloc[best_idx]

        return {
            'experiment_id': best_row['experiment_id'],
            'config': self.configs[best_row['experiment_id']]['config'],
            'metrics': {k: v for k, v in best_row.items() if k not in ['experiment_id', 'timestamp', 'model_path']},
            metric: best_row[metric]
        }

    def get_summary(self):
        """Get summary statistics of all experiments."""
        if self.results_df.empty:
            return "No experiments logged yet."

        summary = []
        summary.append("=" * 80)
        summary.append("EXPERIMENT SUMMARY")
        summary.append("=" * 80)
        summary.append(f"\nTotal experiments: {len(self.results_df)}")

        if 'mae' in self.results_df.columns:
            summary.append(f"\nMAE Statistics:")
            summary.append(f"  Best:  {self.results_df['mae'].min():.3f}")
            summary.append(f"  Worst: {self.results_df['mae'].max():.3f}")
            summary.append(f"  Mean:  {self.results_df['mae'].mean():.3f}")
            summary.append(f"  Std:   {self.results_df['mae'].std():.3f}")

        summary.append("\n" + "=" * 80)

        return "\n".join(summary)


def hyperparameter_search(
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    search_type='grid',
    n_random=20,
    device='cpu'
):
    """
    Perform hyperparameter search.

    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        X_test, y_test: Test data
        search_type: 'grid' or 'random'
        n_random: Number of random combinations (if search_type='random')
        device: Device to train on

    Returns:
        ExperimentTracker with all results
    """
    print("=" * 80)
    print("HYPERPARAMETER SEARCH")
    print("=" * 80)

    # Define hyperparameter space
    param_space = {
        'd_model': [32, 64, 128],
        'nhead': [2, 4, 8],
        'num_encoder_layers': [2, 3, 4],
        'dim_feedforward': [128, 256, 512],
        'dropout': [0.0, 0.1, 0.2],
        'learning_rate': [0.0001, 0.001, 0.01],
        'batch_size': [16, 32, 64],
        'epochs': [50, 100, 150]
    }

    print(f"\nSearch type: {search_type}")
    print(f"\nHyperparameter space:")
    for param, values in param_space.items():
        print(f"  {param}: {values}")

    # Generate combinations
    if search_type == 'grid':
        # Grid search: try all combinations
        param_names = list(param_space.keys())
        param_values = list(param_space.values())
        combinations = list(product(*param_values))

        print(f"\n⚠ Warning: Grid search will try {len(combinations)} combinations!")
        print(f"  This could take a very long time.")
        print(f"  Consider using search_type='random' with fewer combinations.")

        response = input(f"\nContinue with {len(combinations)} combinations? (y/N): ")
        if response.lower() != 'y':
            print("Switching to random search with 20 combinations")
            search_type = 'random'
            n_random = 20

    if search_type == 'random':
        # Random search: sample n_random combinations
        print(f"\nRandom search: {n_random} combinations")

        combinations = []
        for _ in range(n_random):
            combo = tuple(np.random.choice(values) for values in param_space.values())
            combinations.append(combo)

        param_names = list(param_space.keys())

    # Initialize tracker
    tracker = ExperimentTracker()

    print(f"\nStarting search with {len(combinations)} combinations...")
    print("=" * 80)

    # Try each combination
    for i, combo in enumerate(combinations, 1):
        config = dict(zip(param_names, combo))

        print(f"\n{'='*80}")
        print(f"Experiment {i}/{len(combinations)}")
        print(f"{'='*80}")

        print(f"\nConfiguration:")
        for param, value in config.items():
            print(f"  {param}: {value}")

        try:
            # Create model with these hyperparameters
            model = WeatherTransformerModel(
                input_dim=X_train.shape[2],
                d_model=config['d_model'],
                nhead=config['nhead'],
                num_encoder_layers=config['num_encoder_layers'],
                dim_feedforward=config['dim_feedforward'],
                dropout=config['dropout'],
                learning_rate=config['learning_rate'],
                device=device
            )

            # Train
            print(f"\nTraining...")
            model.train(
                X_train, y_train,
                X_val, y_val,
                epochs=config['epochs'],
                batch_size=config['batch_size'],
                verbose=False  # Don't print every epoch
            )

            # Evaluate on validation set
            y_pred_val = model.predict(X_val)
            val_mae = mean_absolute_error(y_val, y_pred_val)
            val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
            val_r2 = r2_score(y_val, y_pred_val)

            # Evaluate on test set
            y_pred_test = model.predict(X_test)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            test_r2 = r2_score(y_test, y_pred_test)

            print(f"\nResults:")
            print(f"  Val MAE:  {val_mae:.3f}°F")
            print(f"  Test MAE: {test_mae:.3f}°F")

            # Save model if it's good
            model_path = None
            if test_mae < 3.0:  # Save if reasonably good
                model_path = f"experiments/model_{i}.pt"
                model.save_model(model_path)

            # Log experiment
            metrics = {
                'val_mae': val_mae,
                'val_rmse': val_rmse,
                'val_r2': val_r2,
                'test_mae': test_mae,
                'test_rmse': test_rmse,
                'test_r2': test_r2,
                'final_train_loss': model.train_losses[-1],
                'final_val_loss': model.val_losses[-1]
            }

            tracker.log_experiment(config, metrics, model_path)

        except Exception as e:
            print(f"\n✗ Error in experiment {i}: {e}")
            # Log failed experiment
            metrics = {
                'val_mae': np.nan,
                'test_mae': np.nan,
                'error': str(e)
            }
            tracker.log_experiment(config, metrics)

        # Show progress
        if i % 5 == 0:
            print("\n" + tracker.get_summary())

    # Final summary
    print("\n" + "=" * 80)
    print("SEARCH COMPLETE!")
    print("=" * 80)

    print(tracker.get_summary())

    # Show best experiment
    best = tracker.get_best_experiment(metric='test_mae', minimize=True)
    if best:
        print(f"\n🏆 BEST EXPERIMENT: {best['experiment_id']}")
        print(f"  Test MAE: {best['test_mae']:.3f}°F")
        print(f"\n  Best config:")
        for param, value in best['config'].items():
            print(f"    {param}: {value}")

    return tracker


# Main script
if __name__ == "__main__":
    print("This module should be imported and used with prepared data.")
    print("\nExample usage:")
    print("""
from tune_transformer import hyperparameter_search
from prepare_transformer_data import TransformerDataPrep

# Prepare your data...
prep = TransformerDataPrep(...)
X, y, metadata = prep.create_sequences(...)

# Split data...
# ... train/val/test split ...

# Run hyperparameter search
tracker = hyperparameter_search(
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    search_type='random',
    n_random=20
)

# Get best model
best = tracker.get_best_experiment(metric='test_mae')
print(best)
    """)
