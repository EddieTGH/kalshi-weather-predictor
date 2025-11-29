"""
Generate Predictions from All Base Models

This script loads trained base models and generates predictions on
train/validation/test sets for ensemble modeling.

Supports:
- Enhanced XGBoost (with forecasts + weather variables)
- Tuned Transformer (temporal model)
- NWS XGBoost (time series features)
"""

import pandas as pd
import numpy as np
import pickle
import os
import sys
from pathlib import Path
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Try to import PyTorch for transformer
try:
    import torch
    HAS_PYTORCH = True
    try:
        from models.transformer_model import WeatherTransformerModel
        HAS_TRANSFORMER_MODEL = True
    except ImportError as e:
        HAS_TRANSFORMER_MODEL = False
        print(f"⚠ Transformer model import failed: {e}")
        print("  Transformer predictions will be skipped")
except ImportError:
    HAS_PYTORCH = False
    HAS_TRANSFORMER_MODEL = False
    print("⚠ PyTorch not available - transformer predictions will be skipped")

# Import XGBoost
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("⚠ XGBoost not available - XGBoost predictions will be skipped")


class PredictionGenerator:
    """
    Generate predictions from all trained base models.
    """

    def __init__(self, data_dir: str = 'data'):
        """
        Initialize prediction generator.

        Args:
            data_dir: Directory containing training data
        """
        self.data_dir = Path(data_dir)
        self.models: Dict = {}
        self.predictions: Dict = {}

    def load_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load training data for predictions.

        Returns:
            Tuple of (features_df, target_series)
        """
        print("\n" + "="*80)
        print("LOADING DATA")
        print("="*80)

        # Try to load enhanced training data (best option)
        enhanced_files = [
            'enhanced_training_data.csv',
            'data/enhanced_training_data.csv',
        ]

        for filepath in enhanced_files:
            if os.path.exists(filepath):
                print(f"✓ Loading enhanced training data from: {filepath}")
                df = pd.read_csv(filepath)
                print(f"  Shape: {df.shape}")
                print(f"  Columns: {list(df.columns[:10])}...")

                # Separate features and target
                if 'TMAX' in df.columns:
                    y = df['TMAX']
                    X = df.drop(columns=['TMAX'])
                elif 'tmax' in df.columns:
                    y = df['tmax']
                    X = df.drop(columns=['tmax'])
                elif 'actual_high' in df.columns:
                    y = df['actual_high']
                    X = df.drop(columns=['actual_high'])
                else:
                    raise ValueError("No target column found (TMAX, tmax, or actual_high)")

                # Drop non-numeric columns (date, timestamps, etc.)
                non_numeric_cols = X.select_dtypes(include=['object']).columns.tolist()
                if non_numeric_cols:
                    print(f"  Dropping non-numeric columns: {non_numeric_cols}")
                    X = X.drop(columns=non_numeric_cols)

                return X, y

        # Fallback: try NWS training data
        nws_files = [
            'nws_daily_training_data.csv',
            'data/nws_daily_training_data.csv',
        ]

        for filepath in nws_files:
            if os.path.exists(filepath):
                print(f"✓ Loading NWS training data from: {filepath}")
                df = pd.read_csv(filepath)
                print(f"  Shape: {df.shape}")

                # Handle different column names
                if 'TMAX' in df.columns:
                    y = df['TMAX']
                    X = df.drop(columns=['TMAX'])
                elif 'tmax' in df.columns:
                    y = df['tmax']
                    X = df.drop(columns=['tmax'])
                else:
                    raise ValueError("No target column found in NWS data")

                # Drop non-numeric columns (date, timestamps, etc.)
                non_numeric_cols = X.select_dtypes(include=['object']).columns.tolist()
                if non_numeric_cols:
                    print(f"  Dropping non-numeric columns: {non_numeric_cols}")
                    X = X.drop(columns=non_numeric_cols)

                return X, y

        raise FileNotFoundError(
            "No training data found. Please run data collection scripts first:\n"
            "  - collect_enhanced_training_data.py (recommended)\n"
            "  - collect_and_prepare_nws_data.py (fallback)"
        )

    def create_splits(self, X: pd.DataFrame, y: pd.Series,
                     train_frac: float = 0.7,
                     val_frac: float = 0.15,
                     test_frac: float = 0.15) -> Dict:
        """
        Create train/val/test splits (time-based).

        Args:
            X: Features DataFrame
            y: Target Series
            train_frac: Fraction for training
            val_frac: Fraction for validation
            test_frac: Fraction for testing

        Returns:
            Dictionary with splits
        """
        print("\n" + "="*80)
        print("CREATING TRAIN/VAL/TEST SPLITS")
        print("="*80)

        n = len(X)
        train_end = int(n * train_frac)
        val_end = train_end + int(n * val_frac)

        splits = {
            'X_train': X.iloc[:train_end],
            'X_val': X.iloc[train_end:val_end],
            'X_test': X.iloc[val_end:],
            'y_train': y.iloc[:train_end],
            'y_val': y.iloc[train_end:val_end],
            'y_test': y.iloc[val_end:],
        }

        print(f"✓ Train: {len(splits['X_train'])} samples")
        print(f"✓ Val:   {len(splits['X_val'])} samples")
        print(f"✓ Test:  {len(splits['X_test'])} samples")

        return splits

    def load_enhanced_xgboost(self, model_path: str = None) -> bool:
        """
        Load Enhanced XGBoost model.

        Args:
            model_path: Path to saved model file

        Returns:
            True if loaded successfully
        """
        if not HAS_XGBOOST:
            return False

        # If specific path provided, try that first
        if model_path and os.path.exists(model_path):
            print(f"  ✓ Loading Enhanced XGBoost from: {model_path}")
            with open(model_path, 'rb') as f:
                saved_data = pickle.load(f)
                # Extract model from dict (BaseModel saves as {'model': ..., 'model_name': ..., 'feature_names': ...})
                self.models['enhanced_xgb'] = saved_data['model'] if isinstance(saved_data, dict) else saved_data
            return True

        # Auto-find most recent model in outputs/ directory
        if os.path.exists('outputs'):
            import glob
            enhanced_models = glob.glob('outputs/enhanced_model_*.pkl')
            if enhanced_models:
                # Sort by modification time, get most recent
                latest_model = max(enhanced_models, key=os.path.getmtime)
                print(f"  ✓ Loading Enhanced XGBoost from: {latest_model}")
                with open(latest_model, 'rb') as f:
                    saved_data = pickle.load(f)
                    self.models['enhanced_xgb'] = saved_data['model'] if isinstance(saved_data, dict) else saved_data
                return True

        # Try other common paths
        search_paths = [
            'enhanced_xgb_model.pkl',
            'models/enhanced_xgb_model.pkl',
            'results/enhanced_xgb/model.pkl',
        ]

        for path in search_paths:
            if os.path.exists(path):
                print(f"  ✓ Loading Enhanced XGBoost from: {path}")
                with open(path, 'rb') as f:
                    saved_data = pickle.load(f)
                    self.models['enhanced_xgb'] = saved_data['model'] if isinstance(saved_data, dict) else saved_data
                return True

        print("  ⚠ Enhanced XGBoost model not found")
        print("    Run: python train_enhanced_model.py")
        return False

    def load_nws_xgboost(self, model_path: str = None) -> bool:
        """
        Load NWS XGBoost model.

        Args:
            model_path: Path to saved model file

        Returns:
            True if loaded successfully
        """
        if not HAS_XGBOOST:
            return False

        # If specific path provided, try that first
        if model_path and os.path.exists(model_path):
            print(f"  ✓ Loading NWS XGBoost from: {model_path}")
            with open(model_path, 'rb') as f:
                saved_data = pickle.load(f)
                self.models['nws_xgb'] = saved_data['model'] if isinstance(saved_data, dict) else saved_data
            return True

        # Auto-find most recent model in outputs/ directory
        if os.path.exists('outputs'):
            import glob
            nws_models = glob.glob('outputs/nws_model_*.pkl')
            if nws_models:
                # Sort by modification time, get most recent
                latest_model = max(nws_models, key=os.path.getmtime)
                print(f"  ✓ Loading NWS XGBoost from: {latest_model}")
                with open(latest_model, 'rb') as f:
                    saved_data = pickle.load(f)
                    self.models['nws_xgb'] = saved_data['model'] if isinstance(saved_data, dict) else saved_data
                return True

        # Try other common paths
        search_paths = [
            'nws_xgb_model.pkl',
            'models/nws_xgb_model.pkl',
            'results/nws_xgb/model.pkl',
        ]

        for path in search_paths:
            if os.path.exists(path):
                print(f"  ✓ Loading NWS XGBoost from: {path}")
                with open(path, 'rb') as f:
                    saved_data = pickle.load(f)
                    self.models['nws_xgb'] = saved_data['model'] if isinstance(saved_data, dict) else saved_data
                return True

        print("  ⚠ NWS XGBoost model not found")
        print("    Run: python train_nws_model.py")
        return False

    def load_transformer(self, experiment_dir: str = None) -> bool:
        """
        Load tuned Transformer model.

        Args:
            experiment_dir: Path to experiment directory

        Returns:
            True if loaded successfully
        """
        if not HAS_PYTORCH or not HAS_TRANSFORMER_MODEL:
            return False

        # If specific experiment dir provided, try that first
        if experiment_dir and os.path.exists(experiment_dir):
            import glob
            # Look for any .pt file in the directory
            model_files = glob.glob(os.path.join(experiment_dir, '*.pt'))
            if model_files:
                # Use the first .pt file found
                print(f"  ✓ Loading Transformer from: {experiment_dir} ({os.path.basename(model_files[0])})")
                self.models['transformer'] = {'path': experiment_dir, 'model_file': model_files[0]}
                return True

        # Auto-find best experiment using all_experiments.csv metadata
        if os.path.exists('experiments/all_experiments.csv'):
            try:
                import glob
                print(f"  → Found experiments/all_experiments.csv, reading...")
                results_df = pd.read_csv('experiments/all_experiments.csv')
                # Find experiment with lowest test_mae
                best_idx = results_df['test_mae'].idxmin()
                best_exp = results_df.loc[best_idx]

                print(f"  → Best experiment: {best_exp.get('experiment_id', 'unknown')}, test MAE: {best_exp['test_mae']:.3f}°F")

                # Check if there's a model_path column (contains full path like 'experiments/model_17.pt')
                if 'model_path' in best_exp.index:
                    model_path = best_exp['model_path']
                    print(f"  → Checking model path from CSV: {model_path}")
                    if os.path.exists(model_path):
                        print(f"  ✓ Loading BEST Transformer from: {model_path}")
                        print(f"    (Best test MAE: {best_exp['test_mae']:.3f}°F)")
                        self.models['transformer'] = {'path': 'experiments', 'model_file': model_path}
                        return True
                    else:
                        print(f"  → Model file does not exist: {model_path}")

                # Also check for model_file column (fallback)
                if 'model_file' in best_exp.index:
                    model_file = best_exp['model_file']
                    model_path = f'experiments/{model_file}'
                    if os.path.exists(model_path):
                        print(f"  ✓ Loading BEST Transformer from: {model_path}")
                        print(f"    (Best test MAE: {best_exp['test_mae']:.3f}°F)")
                        self.models['transformer'] = {'path': 'experiments', 'model_file': model_path}
                        return True

                # Fallback: Try experiment_id directory structure
                exp_timestamp = best_exp.get('experiment_id', '')
                if exp_timestamp:
                    exp_dir = f'experiments/{exp_timestamp}'
                    print(f"  → Checking experiment directory: {exp_dir}")

                    if os.path.exists(exp_dir):
                        model_files = glob.glob(os.path.join(exp_dir, '*.pt'))
                        if model_files:
                            print(f"  ✓ Loading BEST Transformer from: {exp_dir} ({os.path.basename(model_files[0])})")
                            print(f"    (Best test MAE: {best_exp['test_mae']:.3f}°F)")
                            self.models['transformer'] = {'path': exp_dir, 'model_file': model_files[0]}
                            return True
                        else:
                            print(f"  → No .pt files found in {exp_dir}")
                    else:
                        print(f"  → Experiment directory does not exist: {exp_dir}")
                        # Try loading directly from experiments/ with trial number
                        if 'trial' in best_exp.index:
                            trial_num = int(best_exp['trial'])
                            model_path = f'experiments/model_{trial_num}.pt'
                            print(f"  → Trying direct path: {model_path}")
                            if os.path.exists(model_path):
                                print(f"  ✓ Loading BEST Transformer from: {model_path}")
                                print(f"    (Trial {trial_num}, Best test MAE: {best_exp['test_mae']:.3f}°F)")
                                self.models['transformer'] = {'path': 'experiments', 'model_file': model_path}
                                return True

            except Exception as e:
                print(f"  ⚠ Could not read experiments metadata: {e}")
                import traceback
                traceback.print_exc()
                # Fall through to next method
        else:
            print(f"  → experiments/all_experiments.csv not found")

        # Fallback: Find most recent experiment with any .pt file
        if os.path.exists('experiments'):
            import glob
            print(f"  → Searching for experiment directories in experiments/...")
            experiment_dirs = glob.glob('experiments/[0-9]*')  # Timestamp dirs
            print(f"  → Found {len(experiment_dirs)} experiment directories")
            if experiment_dirs:
                # Sort by modification time, get most recent
                for exp_dir in sorted(experiment_dirs, key=os.path.getmtime, reverse=True):
                    print(f"  → Checking: {exp_dir}")
                    model_files = glob.glob(os.path.join(exp_dir, '*.pt'))
                    if model_files:
                        print(f"  ✓ Loading Transformer from: {exp_dir} ({os.path.basename(model_files[0])})")
                        print(f"    (Warning: Using most recent, not necessarily best)")
                        self.models['transformer'] = {'path': exp_dir, 'model_file': model_files[0]}
                        return True
                    else:
                        print(f"  → No .pt files in {exp_dir}")
        else:
            print(f"  → experiments/ directory does not exist")

        # Try other common paths
        search_paths = [
            'experiments/best_transformer',
            'models/transformer',
        ]

        for path in search_paths:
            if os.path.exists(path):
                import glob
                model_files = glob.glob(os.path.join(path, '*.pt'))
                if model_files:
                    print(f"  ✓ Loading Transformer from: {path}")
                    self.models['transformer'] = {'path': path, 'model_file': model_files[0]}
                    return True

        print("  ⚠ Transformer model not found")
        print("    Run: python run_hyperparameter_tuning.py")
        return False

    def generate_xgboost_predictions(self, model_name: str, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions from XGBoost model.

        Args:
            model_name: Model key in self.models
            X: Features DataFrame

        Returns:
            Predictions array
        """
        model = self.models[model_name]

        # Get features the model expects
        if hasattr(model, 'feature_names_in_'):
            # sklearn XGBoost with feature names
            expected_features = model.feature_names_in_
        elif hasattr(model, 'feature_names'):
            # Some XGBoost versions store it here
            expected_features = model.feature_names
        else:
            # Fallback: use all columns
            expected_features = X.columns

        # Select only the features the model was trained on
        # Handle missing features (fill with 0) and extra features (drop)
        X_aligned = pd.DataFrame(index=X.index)
        for feat in expected_features:
            if feat in X.columns:
                X_aligned[feat] = X[feat]
            else:
                # Feature missing in data - fill with 0
                X_aligned[feat] = 0
                print(f"    Warning: Feature '{feat}' missing, filling with 0")

        # Handle different XGBoost formats
        if isinstance(model, xgb.Booster):
            dmatrix = xgb.DMatrix(X_aligned)
            return model.predict(dmatrix)
        else:
            # sklearn-style XGBoost
            return model.predict(X_aligned)

    def generate_all_predictions(self, splits: Dict) -> pd.DataFrame:
        """
        Generate predictions from all loaded models.

        Args:
            splits: Dictionary with X_train, X_val, X_test, etc.

        Returns:
            DataFrame with predictions from all models
        """
        print("\n" + "="*80)
        print("GENERATING PREDICTIONS")
        print("="*80)

        results = {
            'split': [],
            'index': [],
        }

        # Generate predictions for each split
        for split_name in ['train', 'val', 'test']:
            X = splits[f'X_{split_name}']
            y = splits[f'y_{split_name}']

            print(f"\n{split_name.upper()} SET ({len(X)} samples)")
            print("-" * 40)

            for model_name in self.models.keys():
                if model_name in ['enhanced_xgb', 'nws_xgb']:
                    preds = self.generate_xgboost_predictions(model_name, X)

                    # Calculate MAE (handle NaN actuals)
                    valid_mask = ~np.isnan(y.values)
                    if valid_mask.sum() > 0:
                        mae = np.mean(np.abs(preds[valid_mask] - y.values[valid_mask]))
                        n_valid = valid_mask.sum()
                        n_total = len(y)
                        if n_valid < n_total:
                            print(f"  ✓ {model_name}: MAE = {mae:.2f}°F ({n_valid}/{n_total} valid samples)")
                        else:
                            print(f"  ✓ {model_name}: MAE = {mae:.2f}°F")
                    else:
                        print(f"  ✓ {model_name}: MAE = nan°F (no valid actuals in this split)")

                    # Store predictions
                    if model_name not in results:
                        results[model_name] = []
                    results[model_name].extend(preds)

                elif model_name == 'transformer':
                    # Transformer requires sequence data - skip for now
                    print(f"  ⚠ {model_name}: Requires sequence data (skipping)")

            # Store metadata
            results['split'].extend([split_name] * len(X))
            results['index'].extend(X.index)

        # Also store actuals
        results['actual'] = np.concatenate([
            splits['y_train'].values,
            splits['y_val'].values,
            splits['y_test'].values,
        ])

        return pd.DataFrame(results)

    def run(self) -> pd.DataFrame:
        """
        Run full prediction generation pipeline.

        Returns:
            DataFrame with all predictions
        """
        print("\n" + "="*80)
        print("PREDICTION GENERATION PIPELINE")
        print("="*80)

        # Load data
        X, y = self.load_data()

        # Create splits
        splits = self.create_splits(X, y)

        # Load models
        print("\n" + "="*80)
        print("LOADING MODELS")
        print("="*80)

        self.load_enhanced_xgboost()
        self.load_nws_xgboost()
        self.load_transformer()

        if not self.models:
            raise RuntimeError(
                "No models loaded! Please train models first:\n"
                "  - train_enhanced_model.py\n"
                "  - train_nws_model.py\n"
                "  - run_hyperparameter_tuning.py"
            )

        print(f"\n✓ Loaded {len(self.models)} models: {list(self.models.keys())}")

        # Generate predictions
        predictions_df = self.generate_all_predictions(splits)

        # Save predictions
        output_file = 'ensemble/base_model_predictions.csv'
        os.makedirs('ensemble', exist_ok=True)
        predictions_df.to_csv(output_file, index=False)
        print(f"\n✓ Predictions saved to: {output_file}")

        return predictions_df


def main():
    """Main execution function."""
    generator = PredictionGenerator()
    predictions_df = generator.run()

    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Total predictions: {len(predictions_df)}")
    print(f"Models: {[c for c in predictions_df.columns if c not in ['split', 'index', 'actual']]}")
    print(f"\nPreview:")
    print(predictions_df.head())

    print("\n✓ Ready for ensemble modeling!")
    print("  Next: Run ensemble/train_ensemble.py")


if __name__ == '__main__':
    main()
