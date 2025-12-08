"""
Train Temporal Transformer with Optuna Hyperparameter Optimization

Uses Optuna for fast Bayesian hyperparameter search (~30x faster than grid search).
Trains transformer with DAILY FORECASTS as additional features.

Usage:
    python train_with_optuna.py --n_trials 50
"""
import pandas as pd
import numpy as np
import os
import argparse
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

import sys
from pathlib import Path
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from models.transformer_model import WeatherTransformerModel
from prepare_transformer_data import TransformerDataPrep
from enhanced_model_with_forecasting.enhanced_forecast_collector import DailyForecastCollector


# Global data storage (loaded once, used by all trials)
GLOBAL_DATA = {}


def load_and_prepare_data():
    """
    Load and prepare data with daily forecasts.

    Returns preprocessed train/val/test splits.
    """
    print("=" * 80)
    print("LOADING AND PREPARING DATA")
    print("=" * 80)

    # ================================================================
    # Step 1: Load time series data
    # ================================================================
    print("\n📊 Loading time series data...")

    timeseries_file = repo_root / 'data' / 'kden_timeseries_3yr.csv'
    daily_file = repo_root / 'data' / 'raw_weather_data.csv'

    if not timeseries_file.exists():
        raise FileNotFoundError(f"Time series data not found: {timeseries_file}")

    if not daily_file.exists():
        raise FileNotFoundError(f"Daily data not found: {daily_file}")

    df_ts = pd.read_csv(timeseries_file)
    df_ts['valid'] = pd.to_datetime(df_ts['valid'])
    print(f"  ✓ Loaded {len(df_ts):,} time series observations")

    df_daily = pd.read_csv(daily_file)
    df_daily['date'] = pd.to_datetime(df_daily['date']).dt.date
    print(f"  ✓ Loaded {len(df_daily):,} daily highs")

    # ================================================================
    # Step 2: Load daily forecasts
    # ================================================================
    print("\n🌤️  Loading daily forecasts...")

    # Use DailyForecastCollector to get historical forecasts
    collector = DailyForecastCollector()

    # IMPORTANT: OpenMeteo historical API has limits on date range
    # Use only last 3 years to match timeseries data and API limits
    from datetime import date as date_type, timedelta
    end_date = date_type.today()
    start_date = end_date - timedelta(days=3*365)  # Last 3 years

    # Filter daily data to match forecast date range
    print(f"  Filtering data to {start_date} to {end_date} (last 3 years)")
    df_daily = df_daily[(df_daily['date'] >= start_date) & (df_daily['date'] <= end_date)]
    print(f"  ✓ Using {len(df_daily):,} days for training")

    print(f"\n  Fetching forecasts from {start_date} to {end_date}...")
    print(f"  (This may take a few minutes...)")

    df_forecast = collector.fetch_openmeteo_multi_model_forecast(
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d"),
        models=['gfs_seamless', 'icon_seamless', 'gem_seamless']
    )

    if df_forecast is None or df_forecast.empty:
        print("  ⚠ Warning: No forecast data available")
        print("  Training will proceed WITHOUT forecasts (7 features)")
        df_forecast = None
        use_forecasts = False
    else:
        df_forecast['date'] = pd.to_datetime(df_forecast['date']).dt.date
        print(f"  ✓ Loaded forecasts for {len(df_forecast)} days")

        # Check available forecast columns
        forecast_cols = [c for c in df_forecast.columns if 'forecast' in c]
        print(f"  Available forecast columns: {len(forecast_cols)}")
        use_forecasts = True

    # ================================================================
    # Step 3: Prepare sequences
    # ================================================================
    print("\n🔧 Preparing transformer sequences...")

    if use_forecasts:
        print("  Using 9 features (including forecast_high, forecast_low)")
    else:
        print("  Using 7 features (NO forecasts - tmpf, dwpf, sknt, relh, p01i, hour_sin, hour_cos)")

    prep = TransformerDataPrep(
        sequence_hours=12,
        start_hour=6,
        include_forecast=use_forecasts  # Only include forecasts if available
    )

    X, y, metadata = prep.create_sequences(df_ts, df_daily, daily_forecast_df=df_forecast)

    print(f"\n✓ Created {X.shape[0]} sequences")
    print(f"  Shape: {X.shape} (n_samples, seq_len, n_features)")

    # ================================================================
    # Step 4: Train/Val/Test split
    # ================================================================
    print("\n📊 Creating train/val/test splits...")

    n_samples = len(X)
    train_end = int(0.7 * n_samples)
    val_end = int(0.85 * n_samples)

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]

    X_test = X[val_end:]
    y_test = y[val_end:]

    print(f"  Train: {len(X_train):,} samples")
    print(f"  Val:   {len(X_val):,} samples")
    print(f"  Test:  {len(X_test):,} samples")

    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
        'input_dim': X.shape[2]
    }


def objective(trial):
    """
    Optuna objective function.

    Suggests hyperparameters and returns validation MAE.
    """
    # Get data from global storage
    data = GLOBAL_DATA

    # ================================================================
    # Suggest hyperparameters
    # ================================================================
    d_model = trial.suggest_categorical('d_model', [32, 64, 128])
    nhead = trial.suggest_categorical('nhead', [2, 4, 8])
    num_encoder_layers = trial.suggest_int('num_encoder_layers', 2, 4)
    dim_feedforward = trial.suggest_categorical('dim_feedforward', [128, 256, 512])
    dropout = trial.suggest_float('dropout', 0.0, 0.3)
    learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])

    # Ensure d_model is divisible by nhead
    if d_model % nhead != 0:
        # Skip this combination
        raise optuna.TrialPruned()

    print(f"\n{'='*60}")
    print(f"Trial {trial.number}")
    print(f"{'='*60}")
    print(f"  d_model:            {d_model}")
    print(f"  nhead:              {nhead}")
    print(f"  num_encoder_layers: {num_encoder_layers}")
    print(f"  dim_feedforward:    {dim_feedforward}")
    print(f"  dropout:            {dropout:.3f}")
    print(f"  learning_rate:      {learning_rate:.6f}")
    print(f"  weight_decay:       {weight_decay:.6f}")
    print(f"  batch_size:         {batch_size}")

    # ================================================================
    # Create and train model
    # ================================================================
    try:
        model = WeatherTransformerModel(
            input_dim=data['input_dim'],
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            device=data['device']  # Use MPS/CUDA/CPU
        )

        # Train with early stopping
        model.train(
            data['X_train'],
            data['y_train'],
            data['X_val'],
            data['y_val'],
            epochs=100,
            batch_size=batch_size,
            early_stopping_patience=15,
            verbose=False
        )

        # Evaluate on validation set
        y_pred_val = model.predict(data['X_val'])
        val_mae = mean_absolute_error(data['y_val'], y_pred_val)

        print(f"  → Validation MAE: {val_mae:.3f}°F")

        # Report intermediate value for pruning
        trial.report(val_mae, step=0)

        # Check if trial should be pruned
        if trial.should_prune():
            raise optuna.TrialPruned()

        return val_mae

    except Exception as e:
        print(f"  ✗ Trial failed: {e}")
        raise optuna.TrialPruned()


def train_best_model(best_params, data):
    """
    Train final model with best hyperparameters.

    Returns trained model.
    """
    print("\n" + "=" * 80)
    print("TRAINING FINAL MODEL WITH BEST HYPERPARAMETERS")
    print("=" * 80)

    print("\nBest hyperparameters:")
    for param, value in best_params.items():
        print(f"  {param}: {value}")

    # Create model with best hyperparameters
    model = WeatherTransformerModel(
        input_dim=data['input_dim'],
        d_model=best_params['d_model'],
        nhead=best_params['nhead'],
        num_encoder_layers=best_params['num_encoder_layers'],
        dim_feedforward=best_params['dim_feedforward'],
        dropout=best_params['dropout'],
        learning_rate=best_params['learning_rate'],
        weight_decay=best_params['weight_decay'],
        device=data['device']  # Use MPS/CUDA/CPU
    )

    print("\n🏋️  Training final model...")
    print("  (Using early stopping with patience=20)")

    # Train with early stopping
    model.train(
        data['X_train'],
        data['y_train'],
        data['X_val'],
        data['y_val'],
        epochs=200,  # More epochs for final model
        batch_size=best_params['batch_size'],
        early_stopping_patience=20,
        verbose=True
    )

    return model


def evaluate_model(model, data):
    """
    Evaluate model on test set.

    Returns metrics dict.
    """
    print("\n" + "=" * 80)
    print("EVALUATING ON TEST SET")
    print("=" * 80)

    # Predict on test set
    y_pred_test = model.predict(data['X_test'])

    # Calculate metrics
    mae = mean_absolute_error(data['y_test'], y_pred_test)
    rmse = np.sqrt(mean_squared_error(data['y_test'], y_pred_test))
    r2 = r2_score(data['y_test'], y_pred_test)

    errors = y_pred_test - data['y_test']
    mean_error = np.mean(errors)
    underestimate = (errors < 0).sum()
    overestimate = (errors > 0).sum()

    print(f"\n📊 Test Set Performance:")
    print(f"  MAE:  {mae:.2f}°F")
    print(f"  RMSE: {rmse:.2f}°F")
    print(f"  R²:   {r2:.4f}")
    print(f"  Mean Error: {mean_error:+.2f}°F")
    print(f"  Underestimates: {underestimate} ({100*underestimate/len(data['y_test']):.1f}%)")
    print(f"  Overestimates:  {overestimate} ({100*overestimate/len(data['y_test']):.1f}%)")

    # Compare with baselines
    print("\n📈 Comparison with Baselines:")
    print(f"  Partner's XGBoost (historical):  MAE 4.76°F")
    print(f"  Your XGBoost (NWS time series):  MAE 2.65°F")
    print(f"  Enhanced XGBoost (forecasts+wx): MAE 2.04°F")
    print(f"  Temporal Transformer (new):      MAE {mae:.2f}°F")

    # Calculate improvements
    vs_partner = ((4.76 - mae) / 4.76) * 100
    vs_nws = ((2.65 - mae) / 2.65) * 100
    vs_enhanced = ((2.04 - mae) / 2.04) * 100

    print(f"\n  Improvement vs Partner's model:  {vs_partner:+.1f}%")
    print(f"  Improvement vs NWS XGBoost:      {vs_nws:+.1f}%")
    print(f"  Improvement vs Enhanced XGBoost: {vs_enhanced:+.1f}%")

    if mae < 2.04:
        print(f"\n🏆 Transformer BEATS enhanced XGBoost!")
    elif mae < 2.65:
        print(f"\n✅ Transformer beats NWS XGBoost!")
    else:
        print(f"\n📊 XGBoost models still perform better")

    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'mean_error': mean_error,
        'predictions': y_pred_test
    }


def save_results(model, best_params, metrics, data):
    """
    Save model, predictions, and metrics.
    """
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = repo_root / 'outputs' / f'transformer_optuna_{timestamp}'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    model_file = output_dir / 'best_transformer.pt'
    model.save_model(model_file)

    # Save hyperparameters
    params_df = pd.DataFrame([best_params])
    params_file = output_dir / 'best_hyperparameters.csv'
    params_df.to_csv(params_file, index=False)
    print(f"  ✓ Hyperparameters: {params_file}")

    # Save predictions
    predictions_df = pd.DataFrame({
        'actual_high': data['y_test'],
        'predicted_high': metrics['predictions'],
        'error': metrics['predictions'] - data['y_test'],
        'abs_error': np.abs(metrics['predictions'] - data['y_test'])
    })
    predictions_file = output_dir / 'test_predictions.csv'
    predictions_df.to_csv(predictions_file, index=False)
    print(f"  ✓ Predictions: {predictions_file}")

    # Save metrics summary
    metrics_summary = {
        'MAE': metrics['mae'],
        'RMSE': metrics['rmse'],
        'R2': metrics['r2'],
        'Mean_Error': metrics['mean_error'],
        'N_Test': len(data['y_test']),
        'Timestamp': timestamp
    }
    metrics_summary.update(best_params)

    metrics_df = pd.DataFrame([metrics_summary])
    metrics_file = output_dir / 'metrics_summary.csv'
    metrics_df.to_csv(metrics_file, index=False)
    print(f"  ✓ Metrics: {metrics_file}")

    print(f"\n📁 All results saved to: {output_dir}")

    return output_dir


def main():
    parser = argparse.ArgumentParser(description='Train transformer with Optuna')
    parser.add_argument('--n_trials', type=int, default=50,
                        help='Number of Optuna trials (default: 50)')
    parser.add_argument('--timeout', type=int, default=None,
                        help='Timeout in seconds (default: None)')

    args = parser.parse_args()

    print("=" * 80)
    print("TEMPORAL TRANSFORMER TRAINING WITH OPTUNA")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Number of trials: {args.n_trials}")
    print(f"  Timeout: {args.timeout if args.timeout else 'None'}")

    # Check for GPU/MPS
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"\n🖥️  Device: CUDA GPU")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = 'mps'
        print(f"\n🖥️  Device: Apple Silicon GPU (MPS)")
        print(f"  Metal Performance Shaders acceleration enabled")
        print(f"  Training will be significantly faster than CPU!")
    else:
        device = 'cpu'
        print(f"\n🖥️  Device: CPU")
        print(f"  ⚠️  No GPU detected - training will be slower")

    # ================================================================
    # Load and prepare data (once)
    # ================================================================
    global GLOBAL_DATA
    GLOBAL_DATA = load_and_prepare_data()
    GLOBAL_DATA['device'] = device  # Store device for use in trials

    # ================================================================
    # Run Optuna optimization
    # ================================================================
    print("\n" + "=" * 80)
    print(f"RUNNING OPTUNA OPTIMIZATION ({args.n_trials} trials)")
    print("=" * 80)
    print("\nOptuna will try different hyperparameter combinations")
    print("and prune poorly performing trials early.\n")

    # Create study
    study = optuna.create_study(
        direction='minimize',  # Minimize validation MAE
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=0)
    )

    # Run optimization
    study.optimize(
        objective,
        n_trials=args.n_trials,
        timeout=args.timeout,
        show_progress_bar=True
    )

    # ================================================================
    # Results
    # ================================================================
    print("\n" + "=" * 80)
    print("OPTUNA OPTIMIZATION COMPLETE")
    print("=" * 80)

    print(f"\n🏆 Best trial:")
    print(f"  Trial number: {study.best_trial.number}")
    print(f"  Validation MAE: {study.best_value:.3f}°F")

    print(f"\n📊 Best hyperparameters:")
    for param, value in study.best_params.items():
        print(f"  {param}: {value}")

    # ================================================================
    # Train final model with best hyperparameters
    # ================================================================
    final_model = train_best_model(study.best_params, GLOBAL_DATA)

    # ================================================================
    # Evaluate on test set
    # ================================================================
    metrics = evaluate_model(final_model, GLOBAL_DATA)

    # ================================================================
    # Save everything
    # ================================================================
    output_dir = save_results(final_model, study.best_params, metrics, GLOBAL_DATA)

    # ================================================================
    # Summary
    # ================================================================
    print("\n" + "=" * 80)
    print("✓ TRAINING COMPLETE!")
    print("=" * 80)

    print(f"\n🎯 Final Results:")
    print(f"   Test MAE:  {metrics['mae']:.2f}°F")
    print(f"   Test RMSE: {metrics['rmse']:.2f}°F")
    print(f"   Test R²:   {metrics['r2']:.4f}")

    print(f"\n💡 Next Steps:")
    print(f"   1. Review predictions: {output_dir}/test_predictions.csv")
    print(f"   2. Integrate model into ensemble: {output_dir}/best_transformer.pt")
    print(f"   3. Test ensemble performance with improved transformer")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Training interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
