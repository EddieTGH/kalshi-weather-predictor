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

                # Save date column if it exists (needed for transformer)
                dates = None
                if 'date' in X.columns:
                    dates = pd.to_datetime(X['date'])
                    X = X.drop(columns=['date'])

                # Drop other non-numeric columns (timestamps, etc.)
                non_numeric_cols = X.select_dtypes(include=['object']).columns.tolist()
                if non_numeric_cols:
                    print(f"  Dropping non-numeric columns: {non_numeric_cols}")
                    X = X.drop(columns=non_numeric_cols)

                return X, y, dates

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

                # Save date column if it exists (needed for transformer)
                dates = None
                if 'date' in X.columns:
                    dates = pd.to_datetime(X['date'])
                    X = X.drop(columns=['date'])

                # Drop other non-numeric columns (timestamps, etc.)
                non_numeric_cols = X.select_dtypes(include=['object']).columns.tolist()
                if non_numeric_cols:
                    print(f"  Dropping non-numeric columns: {non_numeric_cols}")
                    X = X.drop(columns=non_numeric_cols)

                return X, y, dates

        raise FileNotFoundError(
            "No training data found. Please run data collection scripts first:\n"
            "  - collect_enhanced_training_data.py (recommended)\n"
            "  - collect_and_prepare_nws_data.py (fallback)"
        )

    def create_splits(self, X: pd.DataFrame, y: pd.Series, dates: pd.Series = None,
                     train_frac: float = 0.7,
                     val_frac: float = 0.15,
                     test_frac: float = 0.15) -> Dict:
        """
        Create train/val/test splits (time-based).

        Args:
            X: Features DataFrame
            y: Target Series
            dates: Optional dates Series (for transformer)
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

        # Add dates if available (for transformer)
        if dates is not None:
            splits['dates_train'] = dates.iloc[:train_end]
            splits['dates_val'] = dates.iloc[train_end:val_end]
            splits['dates_test'] = dates.iloc[val_end:]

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

            # First, check for improved NOAA forecast models (partner's improvements)
            noaa_models = glob.glob('outputs/enhanced_with_actual_forecasting_*/enhanced_predictions_w_accurate_forecasts_model_*.pkl')
            if noaa_models:
                # Sort by modification time, get most recent
                latest_model = max(noaa_models, key=os.path.getmtime)
                print(f"  ✓ Loading Enhanced XGBoost (NOAA forecasts) from: {latest_model}")
                with open(latest_model, 'rb') as f:
                    saved_data = pickle.load(f)
                    self.models['enhanced_xgb'] = saved_data['model'] if isinstance(saved_data, dict) else saved_data
                return True

            # Fallback to older models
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
            # Check subdirectories first (new structure)
            nws_models = glob.glob('outputs/nws_*/nws_model_*.pkl')
            if not nws_models:
                # Fallback to old structure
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

        # Check outputs/ directory for Optuna-trained transformers (NEW - highest priority)
        if os.path.exists('outputs'):
            import glob
            # Look for transformer_optuna_* directories
            optuna_dirs = glob.glob('outputs/transformer_optuna_*')
            if optuna_dirs:
                # Sort by modification time, get most recent
                latest_optuna = max(optuna_dirs, key=os.path.getmtime)
                model_files = glob.glob(os.path.join(latest_optuna, 'best_transformer.pt'))
                if model_files:
                    # Read metrics to show performance
                    metrics_file = os.path.join(latest_optuna, 'metrics_summary.csv')
                    if os.path.exists(metrics_file):
                        metrics_df = pd.read_csv(metrics_file)
                        mae = metrics_df['MAE'].values[0]
                        print(f"  ✓ Loading Optuna-tuned Transformer from: {latest_optuna}")
                        print(f"    (Test MAE: {mae:.3f}°F - Optuna optimized)")
                    else:
                        print(f"  ✓ Loading Optuna-tuned Transformer from: {latest_optuna}")
                    self.models['transformer'] = {'path': latest_optuna, 'model_file': model_files[0]}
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

    def load_timeseries_data(self) -> pd.DataFrame:
        """
        Load time series data for transformer predictions.

        Returns:
            DataFrame with hourly observations
        """
        timeseries_files = [
            'data/kden_timeseries_3yr.csv',
            'kden_timeseries_3yr.csv',
        ]

        for filepath in timeseries_files:
            if os.path.exists(filepath):
                print(f"  → Loading timeseries data from: {filepath}")
                df = pd.read_csv(filepath)
                df['valid'] = pd.to_datetime(df['valid'])
                return df

        raise FileNotFoundError("Time series data not found (kden_timeseries_3yr.csv)")

    def generate_transformer_predictions(self, model_info: Dict, dates: pd.Series) -> np.ndarray:
        """
        Generate predictions from transformer model using sequences.

        Args:
            model_info: Dict with 'path' and 'model_file' keys
            dates: Series of dates to predict for

        Returns:
            Array of predictions aligned with dates
        """
        if not HAS_PYTORCH or not HAS_TRANSFORMER_MODEL:
            raise RuntimeError("PyTorch or transformer model not available")

        # Load time series data
        df_ts = self.load_timeseries_data()

        # Load daily data for targets (we just need the date structure)
        df_daily = pd.DataFrame({'date': dates})
        df_daily['date'] = pd.to_datetime(df_daily['date']).dt.date

        # Load transformer model first to check input dimension and hyperparameters
        model_file = model_info['model_file']
        model_dir = model_info['path']
        print(f"  → Loading transformer weights from: {model_file}")

        checkpoint = torch.load(model_file, map_location='cpu')

        # Try to load hyperparameters from CSV file (Optuna models save this)
        hyperparams_file = os.path.join(model_dir, 'best_hyperparameters.csv')
        config = checkpoint.get('config', {})

        if os.path.exists(hyperparams_file):
            print(f"  → Loading hyperparameters from: {hyperparams_file}")
            hp_df = pd.read_csv(hyperparams_file)
            if len(hp_df) > 0:
                hp = hp_df.iloc[0]
                config = {
                    'd_model': int(hp['d_model']),
                    'nhead': int(hp['nhead']),
                    'num_encoder_layers': int(hp['num_encoder_layers']),
                    'dim_feedforward': int(hp['dim_feedforward']),
                    'dropout': float(hp['dropout']),
                    'learning_rate': float(hp['learning_rate']),
                    'weight_decay': float(hp['weight_decay']),
                    'batch_size': int(hp['batch_size'])
                }
                print(f"  → Loaded config: {config}")

        # Get input dimension
        input_dim = checkpoint.get('input_dim', None)

        # If input_dim not in checkpoint, infer from model weights
        if input_dim is None and 'model_state_dict' in checkpoint:
            input_dim = checkpoint['model_state_dict']['input_projection.weight'].shape[1]
            print(f"  → Inferred input_dim={input_dim} from checkpoint weights")

        # Determine if model was trained with forecasts (9 features) or without (7 features)
        include_forecast = (input_dim == 9)
        if include_forecast:
            print(f"  → Model uses forecasts (9 features)")
        else:
            print(f"  → Model does NOT use forecasts (7 features)")

        # If forecasts are needed, try to load them
        df_forecast = None
        if include_forecast:
            try:
                # Try to load forecast history if it exists
                forecast_file = 'data/forecast_history.csv'
                if os.path.exists(forecast_file):
                    print(f"  → Loading forecast data from: {forecast_file}")
                    df_forecast = pd.read_csv(forecast_file)
                    df_forecast['date'] = pd.to_datetime(df_forecast['date']).dt.date
                else:
                    print(f"  ⚠ Warning: Forecast file not found, will use NaN for forecasts")
            except Exception as e:
                print(f"  ⚠ Warning: Could not load forecasts: {e}")

        # Create sequences using TransformerDataPrep
        from temporal_transformer.prepare_transformer_data import TransformerDataPrep

        prep = TransformerDataPrep(
            sequence_hours=12,
            start_hour=6,  # 6 AM to 6 PM
            include_forecast=include_forecast  # Match model's training config
        )

        print(f"  → Creating sequences for {len(dates)} days...")
        X_seq, y_seq, metadata = prep.create_sequences(df_ts, df_daily, daily_forecast_df=df_forecast)

        # Verify input dimension matches
        if X_seq.shape[2] != input_dim:
            raise ValueError(f"Sequence feature dim {X_seq.shape[2]} doesn't match model input dim {input_dim}")

        # Infer d_model from saved weights if not in config
        if 'd_model' not in config and 'model_state_dict' in checkpoint:
            # d_model can be inferred from input_projection.weight shape
            d_model = checkpoint['model_state_dict']['input_projection.weight'].shape[0]
            print(f"  → Inferred d_model={d_model} from checkpoint weights")
        else:
            d_model = config.get('d_model', 64)

        # Create model
        from models.transformer_model import TemporalTransformer
        model = TemporalTransformer(
            input_dim=input_dim,
            d_model=d_model,
            nhead=config.get('nhead', 4),
            num_encoder_layers=config.get('num_encoder_layers', 3),
            dim_feedforward=config.get('dim_feedforward', 256),
            dropout=config.get('dropout', 0.1)
        )

        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        # Generate predictions
        print(f"  → Generating predictions...")
        with torch.no_grad():
            # Transformer expects (seq_len, batch_size, input_dim)
            # X_seq is (batch_size, seq_len, input_dim), so transpose
            X_tensor = torch.FloatTensor(X_seq).transpose(0, 1)  # (seq_len, batch, features)
            output = model(X_tensor)

            # Handle output shape - model returns (batch_size, 1) or (batch_size,)
            if len(output.shape) > 1:
                predictions = output.squeeze(-1).numpy()  # Remove last dimension
            else:
                predictions = output.numpy()

            print(f"  → Generated {len(predictions)} predictions")

        return predictions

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
                    # Transformer uses time-series sequences
                    if f'dates_{split_name}' in splits:
                        try:
                            model_info = self.models[model_name]
                            dates = splits[f'dates_{split_name}']
                            preds = self.generate_transformer_predictions(model_info, dates)

                            # Calculate MAE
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
                        except Exception as e:
                            print(f"  ⚠ {model_name}: Error generating predictions: {e}")
                            import traceback
                            traceback.print_exc()
                    else:
                        print(f"  ⚠ {model_name}: No dates available, skipping")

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
        X, y, dates = self.load_data()

        # Create splits
        splits = self.create_splits(X, y, dates)

        # Load models
        print("\n" + "="*80)
        print("LOADING MODELS")
        print("="*80)

        self.load_enhanced_xgboost()
        # self.load_nws_xgboost()  # DISABLED for 2-model ensemble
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
