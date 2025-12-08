#!/usr/bin/env python3
"""
Make ensemble prediction for today's max temperature.

This script:
1. Collects latest weather data from IEM
2. Fetches current forecasts from OpenMeteo
3. Prepares features for ensemble models
4. Generates prediction with uncertainty (μ, σ)

To run at any point during the day to predict today's high.
"""

# IMPORTANT: Set threading environment variables BEFORE any imports
# This prevents PyTorch/MKL threading conflicts that can cause hangs
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import sys
from pathlib import Path
import pickle
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta

# Add paths
repo_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / 'ensemble'))

from ensemble.weighted_ensemble import WeightedEnsemble
from models.shared.iem_api import IEMDataAPI
from models.shared.timeseries_features import TimeSeriesFeatureEngineer
from enhanced_model_with_forecasting.enhanced_forecast_collector import DailyForecastCollector


def collect_todays_data(cutoff_hour=None, prediction_date=None):
    """
    Collect weather data and create features for prediction.

    Args:
        cutoff_hour: If specified, only use observations before this hour.
                    If None, uses current hour.
        prediction_date: Date to predict. If None, determined automatically:
                        - If before 8 PM: predict today's high
                        - If after 8 PM: predict tomorrow's high

    Returns:
        Tuple of (features_df, target_date):
            features_df: DataFrame with one row containing all features
            target_date: The date being predicted
    """
    print("📊 Collecting weather data for prediction...")

    now = datetime.now()
    today = date.today()

    # Determine target prediction date
    if prediction_date is None:
        if now.hour >= 20:  # After 8 PM, predict tomorrow
            prediction_date = today + timedelta(days=1)
            print(f"   ⏰ After 8 PM - predicting tomorrow: {prediction_date}")
        else:
            prediction_date = today
            print(f"   ⏰ Before 8 PM - predicting today: {prediction_date}")
    else:
        print(f"   🎯 Target prediction date: {prediction_date}")

    # Determine cutoff hour
    if cutoff_hour is None:
        cutoff_hour = now.hour

    print(f"   Using observations up to hour {cutoff_hour}")

    # ================================================================
    # Step 1: Fetch time-series observations from NWS (today)
    # ================================================================
    print("\n   📡 Fetching NWS observations...")

    iem = IEMDataAPI(station_id='KDEN')

    # Try NWS API first (most recent, 5-minute intervals, last ~28 hours)
    df_ts = iem.fetch_nws_observations(limit=400)

    # Fallback to standard IEM if NWS fails
    if df_ts is None or df_ts.empty:
        print("   ⚠ NWS API unavailable, falling back to IEM archive...")
        start_time = datetime.combine(today, datetime.min.time())
        end_time = datetime.now()

        df_ts = iem.fetch_observations(
            start_date=start_time.strftime("%Y-%m-%d"),
            end_date=end_time.strftime("%Y-%m-%d")
        )

    if df_ts is None or df_ts.empty:
        print("   ⚠ Warning: No observations found for today")
        return None

    print(f"   ✓ Retrieved {len(df_ts)} observations")

    # Prepare time series data
    df_ts['temp_f_cleaned'] = df_ts['tmpf']
    df_ts['date'] = df_ts['valid'].dt.date

    # ================================================================
    # Step 2: Fetch current forecasts from OpenMeteo
    # ================================================================
    print("\n   🌤️  Fetching current forecasts...")

    collector = DailyForecastCollector()

    # Calculate how many days ahead to forecast
    days_ahead = (prediction_date - today).days + 1

    df_forecast = collector.fetch_current_multi_model_forecast(
        models=['gfs_seamless', 'icon_seamless', 'gem_seamless'],
        forecast_days=max(1, days_ahead)
    )

    if df_forecast is None or df_forecast.empty:
        print("   ⚠ Warning: No forecast data available")
        df_forecast = None
    else:
        # Extract forecast for the target prediction date
        df_forecast = df_forecast[df_forecast['date'] == prediction_date].copy()
        if df_forecast.empty:
            print(f"   ⚠ Warning: No forecast found for {prediction_date}")
            df_forecast = None
        else:
            print(f"   ✓ Retrieved forecasts for {prediction_date} from {len([c for c in df_forecast.columns if 'forecast' in c and 'high' in c])} models")

    # ================================================================
    # Step 3: Load historical daily highs for lag features
    # ================================================================
    print("\n   📈 Loading historical daily highs for lag features...")

    daily_file = repo_root / 'data' / 'raw_weather_data.csv'

    if daily_file.exists():
        df_daily = pd.read_csv(daily_file)
        df_daily['date'] = pd.to_datetime(df_daily['date']).dt.date
        print(f"   ✓ Loaded {len(df_daily)} historical days")
    else:
        print(f"   ⚠ Warning: Daily data not found: {daily_file}")
        df_daily = None

    # ================================================================
    # Step 4: Create features using TimeSeriesFeatureEngineer
    # ================================================================
    print("\n   🔧 Creating features...")

    fe = TimeSeriesFeatureEngineer(target_column='TMAX')

    features_df = fe.create_all_features(
        timeseries_df=df_ts,
        daily_df=df_daily,
        forecast_df=df_forecast,
        cutoff_hour=cutoff_hour
    )

    if features_df.empty:
        print("   ⚠ Error: No features created")
        return None, None

    # Filter to only the target prediction date
    features_df['date'] = pd.to_datetime(features_df['date']).dt.date

    if prediction_date in features_df['date'].values:
        # Direct match - use features for that date
        features_df = features_df[features_df['date'] == prediction_date].copy()
        print(f"   ✓ Created {len(features_df.columns)} features for {prediction_date}")
    else:
        # Predicting future date (e.g., tomorrow)
        # Use most recent observations, but adjust temporal features and forecasts
        print(f"   ⚠ Warning: No observations for {prediction_date} yet")
        print(f"      Available dates: {features_df['date'].values}")
        print(f"      Using latest observations with adjusted temporal features")

        # Use most recent date's features as base
        features_df = features_df.iloc[[-1]].copy()

        # Adjust temporal features for prediction_date
        features_df['date'] = prediction_date
        features_df['day_of_year'] = prediction_date.timetuple().tm_yday
        features_df['month'] = prediction_date.month
        features_df['day_of_week'] = prediction_date.weekday()

        # Update cyclical encodings
        day_of_year = prediction_date.timetuple().tm_yday
        features_df['day_of_year_sin'] = np.sin(2 * np.pi * day_of_year / 365.25)
        features_df['day_of_year_cos'] = np.cos(2 * np.pi * day_of_year / 365.25)

        month = prediction_date.month
        features_df['month_sin'] = np.sin(2 * np.pi * (month - 1) / 12)
        features_df['month_cos'] = np.cos(2 * np.pi * (month - 1) / 12)

        print(f"      Adjusted temporal features for {prediction_date}")

    return features_df, prediction_date


def prepare_xgboost_features(features_df, model=None):
    """
    Prepare features for XGBoost models.

    Args:
        features_df: DataFrame with features from TimeSeriesFeatureEngineer
        model: XGBoost model to extract expected feature names from

    Returns:
        DataFrame with same columns as training data (minus date and target)
    """
    print("🔧 Preparing XGBoost features...")

    df = features_df.copy()

    # Remove columns that XGBoost can't handle
    cols_to_drop = []

    # Drop date/datetime columns
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]) or col in ['date', 'TMAX']:
            cols_to_drop.append(col)

    if cols_to_drop:
        print(f"   Dropping non-numeric columns: {cols_to_drop}")
        df = df.drop(columns=cols_to_drop)

    # If model provided, align features to match training data
    if model is not None and hasattr(model, 'feature_names_in_'):
        expected_features = model.feature_names_in_

        # Drop extra columns not in training
        extra_cols = [c for c in df.columns if c not in expected_features]
        if extra_cols:
            print(f"   Dropping extra columns not in training: {extra_cols}")
            df = df.drop(columns=extra_cols)

        # Add missing columns with NaN (shouldn't happen, but just in case)
        missing_cols = [c for c in expected_features if c not in df.columns]
        if missing_cols:
            print(f"   ⚠️  Warning: Missing features (will use 0): {missing_cols}")
            for col in missing_cols:
                df[col] = 0

        # Reorder columns to match training data
        df = df[expected_features]

    print(f"   ✓ Prepared {len(df.columns)} features for XGBoost")

    return df


def prepare_transformer_sequence(target_date, uses_forecasts=False):
    """
    Prepare time-series sequence for Transformer.

    Note: Transformer needs 12 hours of observations (6 AM to 6 PM).
    If predicting a future date, we use the most recent available sequence.

    Args:
        target_date: Date to create sequence for (can be today or future)
        uses_forecasts: If True, loads forecast data and includes in sequence (9 features)
                       If False, uses only observation features (7 features)

    Returns sequence of shape (1, 12, 7) or (1, 12, 9) for transformer input.
    """
    print("🔧 Preparing Transformer sequence...")

    # If predicting future date, use today's sequence
    today = date.today()
    if target_date > today:
        print(f"   ℹ️  Target date {target_date} is in the future")
        print(f"      Using observations from today ({today}) for sequence")
        sequence_date = today
    else:
        sequence_date = target_date

    # Load historical time-series data
    ts_file = repo_root / 'data' / 'kden_timeseries_3yr.csv'

    if not ts_file.exists():
        print(f"   ⚠ Time-series data not found: {ts_file}")
        return None

    df_ts = pd.read_csv(ts_file)
    df_ts['valid'] = pd.to_datetime(df_ts['valid'])

    # Fetch today's observations and append to historical data
    iem = IEMDataAPI(station_id='KDEN')

    # Try NWS API first (most recent, 5-minute intervals)
    df_today = iem.fetch_nws_observations(limit=400)

    # Fallback to standard IEM if NWS fails
    if df_today is None or df_today.empty:
        start_time = datetime.combine(sequence_date, datetime.min.time())
        end_time = datetime.now()

        df_today = iem.fetch_observations(
            start_date=start_time.strftime("%Y-%m-%d"),
            end_date=end_time.strftime("%Y-%m-%d")
        )

    if df_today is not None and not df_today.empty:
        # Combine with historical data
        df_ts = pd.concat([df_ts, df_today], ignore_index=True)
        print(f"   ✓ Added {len(df_today)} observations from today")

    # Load forecast data if needed
    df_forecast = None
    if uses_forecasts:
        forecast_file = repo_root / 'data' / 'forecast_history.csv'
        if forecast_file.exists():
            print(f"   ✓ Loading historical forecast data")
            df_forecast = pd.read_csv(forecast_file)
            df_forecast['date'] = pd.to_datetime(df_forecast['date']).dt.date
        else:
            print(f"   ⚠ Forecast history not found: {forecast_file}")
            df_forecast = pd.DataFrame()

        # Fetch forecast for target date and add to dataframe
        print(f"   ✓ Fetching current forecast for target date")
        collector = DailyForecastCollector()

        # Calculate days ahead
        days_ahead = (target_date - today).days + 1

        df_target_forecast = collector.fetch_current_multi_model_forecast(
            models=['gfs_seamless', 'icon_seamless', 'gem_seamless'],
            forecast_days=max(1, days_ahead)
        )

        if df_target_forecast is not None and not df_target_forecast.empty:
            # Extract target date's forecast
            df_target_forecast = df_target_forecast[df_target_forecast['date'] == target_date].copy()

            # Add to forecast dataframe
            if not df_forecast.empty:
                df_forecast = pd.concat([df_forecast, df_target_forecast], ignore_index=True)
            else:
                df_forecast = df_target_forecast

            print(f"      Added forecast for {target_date}")

    # Create sequence using TransformerDataPrep
    from temporal_transformer.prepare_transformer_data import TransformerDataPrep

    prep = TransformerDataPrep(
        sequence_hours=12,
        start_hour=6,
        include_forecast=uses_forecasts
    )

    # Try to create sequence for the sequence_date
    df_daily = pd.DataFrame({'date': [sequence_date]})

    try:
        X_seq, y_seq, metadata = prep.create_sequences(
            df_ts,
            df_daily,
            daily_forecast_df=df_forecast if uses_forecasts else None,
            allow_nan=True  # Allow NaN for prediction mode
        )

        if X_seq is not None and len(X_seq) > 0:
            print(f"   ✓ Created sequence for {sequence_date}: {X_seq.shape}")

            # Impute NaN values (PyTorch can't handle NaN)
            if np.isnan(X_seq).any():
                print(f"   ⚠ Imputing NaN values in sequence")
                # Forward fill along time axis, then backward fill, then use 0
                for i in range(X_seq.shape[2]):  # For each feature
                    feature_data = X_seq[0, :, i]  # (seq_len,)
                    if np.isnan(feature_data).any():
                        # Forward fill
                        mask = np.isnan(feature_data)
                        idx = np.where(~mask, np.arange(len(feature_data)), 0)
                        np.maximum.accumulate(idx, out=idx)
                        feature_data = feature_data[idx]
                        # Backward fill
                        mask = np.isnan(feature_data)
                        idx = np.where(~mask, np.arange(len(feature_data)), len(feature_data) - 1)
                        idx = np.minimum.accumulate(idx[::-1])[::-1]
                        feature_data = feature_data[idx]
                        # Fill remaining with 0
                        feature_data = np.nan_to_num(feature_data, nan=0.0)
                        X_seq[0, :, i] = feature_data
                print(f"   ✓ Imputed NaN values")

            return X_seq

        # If no sequence created, try yesterday
        print(f"   ⚠ Insufficient data for {sequence_date} (too early in day)")
        print(f"   ↩️  Using yesterday's observations instead...")

        yesterday = sequence_date - timedelta(days=1)
        df_daily_yesterday = pd.DataFrame({'date': [yesterday]})

        X_seq, y_seq, metadata = prep.create_sequences(
            df_ts,
            df_daily_yesterday,
            daily_forecast_df=df_forecast if uses_forecasts else None,
            allow_nan=True  # Allow NaN for prediction mode
        )

        if X_seq is not None and len(X_seq) > 0:
            print(f"   ✓ Created sequence using yesterday's data: {X_seq.shape}")

            # Impute NaN values (PyTorch can't handle NaN)
            if np.isnan(X_seq).any():
                print(f"   ⚠ Imputing NaN values in sequence")
                for i in range(X_seq.shape[2]):  # For each feature
                    feature_data = X_seq[0, :, i]  # (seq_len,)
                    if np.isnan(feature_data).any():
                        # Forward fill, backward fill, then use 0
                        mask = np.isnan(feature_data)
                        idx = np.where(~mask, np.arange(len(feature_data)), 0)
                        np.maximum.accumulate(idx, out=idx)
                        feature_data = feature_data[idx]
                        mask = np.isnan(feature_data)
                        idx = np.where(~mask, np.arange(len(feature_data)), len(feature_data) - 1)
                        idx = np.minimum.accumulate(idx[::-1])[::-1]
                        feature_data = feature_data[idx]
                        feature_data = np.nan_to_num(feature_data, nan=0.0)
                        X_seq[0, :, i] = feature_data
                print(f"   ✓ Imputed NaN values")

            return X_seq
        else:
            print(f"   ⚠ Could not create sequence for {sequence_date} or yesterday")
            return None

    except Exception as e:
        print(f"   ⚠ Error creating sequence: {e}")
        return None


def load_ensemble():
    """
    Load the ensemble model.

    Note: The ensemble model ONLY contains learned weights for combining
    base model predictions. It does NOT contain the base models themselves.

    The workflow is:
    1. Run base models (Enhanced XGB, NWS XGB, Transformer) to get predictions
    2. Feed those predictions into ensemble
    3. Ensemble applies learned weights to combine them into (μ, σ)
    """
    print("\n📦 Loading ensemble model...")

    ensemble_path = repo_root / 'ensemble' / 'best_ensemble.pkl'

    if not ensemble_path.exists():
        print(f"   ✗ Ensemble not found: {ensemble_path}")
        return None

    with open(ensemble_path, 'rb') as f:
        ensemble = pickle.load(f)

    print(f"   ✓ Loaded ensemble")
    print(f"   ℹ️  Ensemble contains weights only - needs base model predictions as inputs")

    return ensemble


def load_base_models():
    """
    Load base models needed for 2-model ensemble prediction.

    Returns dict with Enhanced XGBoost and Transformer models.
    """
    print("\n📦 Loading base models...")

    models = {}

    # Load Enhanced XGBoost (NOAA forecasts)
    import glob
    enhanced_models = glob.glob(str(repo_root / 'outputs' / 'enhanced_with_actual_forecasting_*' / '*_model_*.pkl'))

    if not enhanced_models:
        # Fallback to older enhanced models
        enhanced_models = glob.glob(str(repo_root / 'outputs' / 'enhanced_*' / '*_model_*.pkl'))

    if enhanced_models:
        path = max(enhanced_models, key=lambda p: Path(p).stat().st_mtime)  # Most recent
        print(f"   Loading Enhanced XGBoost: {Path(path).parent.name}")
        with open(path, 'rb') as f:
            saved = pickle.load(f)
            models['enhanced_xgb'] = saved['model'] if isinstance(saved, dict) else saved

    # NWS XGBoost - DISABLED for 2-model ensemble
    # (Ensemble trained without NWS model)

    # Load Transformer (Optuna-tuned)
    import torch
    from models.transformer_model import TemporalTransformer

    # Look for Optuna-trained transformer
    optuna_dirs = glob.glob(str(repo_root / 'outputs' / 'transformer_optuna_*'))

    if optuna_dirs:
        latest_optuna = max(optuna_dirs, key=lambda p: Path(p).stat().st_mtime)
        transformer_path = Path(latest_optuna) / 'best_transformer.pt'
        hyperparams_file = Path(latest_optuna) / 'best_hyperparameters.csv'

        if transformer_path.exists():
            print(f"   Loading Optuna Transformer: {Path(latest_optuna).name}")

            checkpoint = torch.load(transformer_path, map_location='cpu')

            # Load hyperparameters from CSV
            config = checkpoint.get('config', {})
            if hyperparams_file.exists():
                hp_df = pd.read_csv(hyperparams_file)
                if len(hp_df) > 0:
                    hp = hp_df.iloc[0]
                    config = {
                        'd_model': int(hp['d_model']),
                        'nhead': int(hp['nhead']),
                        'num_encoder_layers': int(hp['num_encoder_layers']),
                        'dim_feedforward': int(hp['dim_feedforward']),
                        'dropout': float(hp['dropout'])
                    }
                    print(f"      Loaded hyperparameters from CSV")

            # Get input dimension
            input_dim = checkpoint.get('input_dim', None)
            if input_dim is None and 'model_state_dict' in checkpoint:
                input_dim = checkpoint['model_state_dict']['input_projection.weight'].shape[1]

            # Create model with correct architecture
            model = TemporalTransformer(
                input_dim=input_dim,
                d_model=config.get('d_model', 128),
                nhead=config.get('nhead', 4),
                num_encoder_layers=config.get('num_encoder_layers', 4),
                dim_feedforward=config.get('dim_feedforward', 128),
                dropout=config.get('dropout', 0.1)
            )

            # Load weights and set to eval mode
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()

            models['transformer'] = {
                'model': model,
                'input_dim': input_dim,
                'uses_forecasts': (input_dim == 9)
            }

            print(f"      Input features: {input_dim} ({'with forecasts' if input_dim == 9 else 'no forecasts'})")

    print(f"\n   ✓ Loaded {len(models)} base models")
    return models


def make_prediction(base_models, ensemble, features_df, transformer_seq):
    """
    Run base models and combine via ensemble to get (μ, σ).

    Workflow:
    1. Run each base model to get individual predictions
    2. Feed predictions into ensemble
    3. Ensemble combines using learned weights → (μ, σ)

    Args:
        base_models: Dict with enhanced_xgb and transformer (2-model ensemble)
        ensemble: WeightedEnsemble model (contains weights only)
        features_df: DataFrame with ALL features (will be filtered per model)
        transformer_seq: Tensor/array with sequence for Transformer

    Returns:
        dict with mu, sigma, and individual model predictions
    """
    print("\n🎯 Generating base model predictions...")

    predictions = {}

    # Enhanced XGBoost - uses full feature set
    if 'enhanced_xgb' in base_models:
        enhanced_features = prepare_xgboost_features(features_df, model=base_models['enhanced_xgb'])
        pred = base_models['enhanced_xgb'].predict(enhanced_features)[0]
        predictions['enhanced_xgb'] = pred
        print(f"   Enhanced XGBoost: {pred:.1f}°F")

    # Transformer - uses 12-hour sequence
    if 'transformer' in base_models and transformer_seq is not None:
        import torch
        transformer_info = base_models['transformer']
        model = transformer_info['model']

        with torch.no_grad():
            # Transpose to (seq_len, batch, features)
            X_tensor = torch.FloatTensor(transformer_seq).transpose(0, 1)
            output = model(X_tensor)
            pred = output.squeeze().item()
            predictions['transformer'] = pred
            print(f"   Transformer:      {pred:.1f}°F")

    # Ensemble combines base predictions
    if ensemble is not None and len(predictions) > 0:
        print("\n🎲 Combining via 2-model ensemble...")

        # Create predictions DataFrame
        pred_df = pd.DataFrame([predictions])

        # Get ensemble prediction with uncertainty
        mu, sigma = ensemble.predict_dist(pred_df)

        print(f"\n   📊 ENSEMBLE PREDICTION:")
        print(f"      Mean (μ):     {mu[0]:.1f}°F")
        print(f"      Std Dev (σ):  {sigma[0]:.1f}°F")
        print(f"      95% Range:    {mu[0]-2*sigma[0]:.1f}°F - {mu[0]+2*sigma[0]:.1f}°F")

        return {
            'mu': mu[0],
            'sigma': sigma[0],
            'predictions': predictions
        }

    # If no ensemble, just return base predictions
    return {'predictions': predictions}


def main():
    print("=" * 80)
    print("ENSEMBLE PREDICTION")
    print("=" * 80)
    print(f"\nCurrent Date: {date.today()}")
    print(f"Current Time: {datetime.now().strftime('%H:%M')}\n")

    # Step 1: Collect data
    features_df, prediction_date = collect_todays_data()

    if features_df is None or features_df.empty:
        print("\n❌ Failed to collect data")
        return

    print(f"\n🎯 Predicting high temperature for: {prediction_date}")

    # Step 2: Load models
    base_models = load_base_models()
    ensemble = load_ensemble()

    if not base_models:
        print("\n❌ No base models found! Train models first.")
        return

    # Step 3: Prepare sequence for Transformer
    # Check if transformer uses forecasts
    uses_forecasts = False
    if 'transformer' in base_models:
        uses_forecasts = base_models['transformer'].get('uses_forecasts', False)

    transformer_seq = prepare_transformer_sequence(prediction_date, uses_forecasts=uses_forecasts)

    # Step 4: Make prediction (features will be aligned per model inside)
    result = make_prediction(base_models, ensemble, features_df, transformer_seq)

    print("\n" + "=" * 80)
    print(f"✓ PREDICTION COMPLETE FOR {prediction_date}")
    print("=" * 80)

    if 'mu' in result:
        print(f"\n📈 Prediction for {prediction_date}:")
        print(f"   Ensemble μ = {result['mu']:.1f}°F")
        print(f"   Ensemble σ = {result['sigma']:.1f}°F")
        print(f"   95% Range:  {result['mu']-2*result['sigma']:.1f}°F - {result['mu']+2*result['sigma']:.1f}°F")
        print(f"\n   Individual models:")
        for model, pred in result['predictions'].items():
            print(f"     {model}: {pred:.1f}°F")
        print(f"\n   💡 For Kalshi markets:")
        print(f"   • Range market (84-85°F): P = CDF(85, μ, σ) - CDF(84, μ, σ)")
        print(f"   • Upper tail (≥88°F):     P = 1 - CDF(88, μ, σ)")
        print(f"   • Lower tail (<84°F):     P = CDF(84, μ, σ)")
    else:
        print(f"\n⚠️  No ensemble available - showing base predictions only:")
        for model, pred in result['predictions'].items():
            print(f"   {model}: {pred:.1f}°F")

    return result


if __name__ == '__main__':
    main()
