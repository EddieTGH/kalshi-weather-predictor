#!/usr/bin/env python3
"""
Make ensemble prediction for today's max temperature.

This script:
1. Collects latest weather data
2. Prepares features for XGBoost models
3. Prepares sequences for Transformer
4. Runs all 3 base models
5. Combines via ensemble to get (μ, σ)
"""

import sys
from pathlib import Path
import pickle
import pandas as pd
import numpy as np
from datetime import datetime, date

# Add paths
repo_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / 'ensemble'))

from ensemble.weighted_ensemble import WeightedEnsemble


def collect_todays_data():
    """
    Collect today's weather data.

    TODO: Integrate with your data collection scripts
    For now, returns dummy data structure
    """
    print("📊 Collecting today's weather data...")

    # You'll need to:
    # 1. Fetch morning observations from IEM/NOAA
    # 2. Fetch latest forecasts
    # 3. Calculate features (temp_max_so_far, temp_mean_morning, etc.)

    # For now, return structure showing what's needed
    print("   ⚠ Using dummy data - integrate with your data collection!")

    return {
        'date': date.today(),
        # Add all features your XGBoost models expect
        'temp_max_so_far': 45.0,
        'temp_min_morning': 38.0,
        'temp_mean_morning': 42.0,
        # ... add all other features
    }


def prepare_xgboost_features(today_data):
    """
    Prepare features for XGBoost models.

    Returns DataFrame with same columns as training data.
    """
    print("🔧 Preparing XGBoost features...")

    # Convert dict to DataFrame
    df = pd.DataFrame([today_data])

    # Remove date column (XGBoost doesn't use it)
    if 'date' in df.columns:
        df = df.drop(columns=['date'])

    return df


def prepare_transformer_sequence(today_date):
    """
    Prepare time-series sequence for Transformer.

    Returns sequence of shape (1, 12, 7) for transformer input.
    """
    print("🔧 Preparing Transformer sequence...")

    # Load time-series data
    ts_file = repo_root / 'data' / 'kden_timeseries_3yr.csv'

    if not ts_file.exists():
        print(f"   ⚠ Time-series data not found: {ts_file}")
        return None

    df_ts = pd.read_csv(ts_file)
    df_ts['valid'] = pd.to_datetime(df_ts['valid'])

    # Create sequence using TransformerDataPrep
    from temporal_transformer.prepare_transformer_data import TransformerDataPrep

    prep = TransformerDataPrep(sequence_hours=12, start_hour=6)

    # Create dummy daily dataframe with just today's date
    df_daily = pd.DataFrame({'date': [today_date]})

    try:
        X_seq, y_seq, metadata = prep.create_sequences(df_ts, df_daily)
        print(f"   ✓ Created sequence: {X_seq.shape}")
        return X_seq
    except Exception as e:
        print(f"   ⚠ Error creating sequence: {e}")
        return None


def load_models():
    """Load all trained models."""
    print("\n📦 Loading trained models...")

    models = {}

    # Load Enhanced XGBoost (NOAA)
    enhanced_paths = [
        repo_root / 'outputs' / 'enhanced_with_actual_forecasting_20251128_173314' / 'enhanced_predictions_w_accurate_forecasts_model_20251128_173314.pkl',
        repo_root / 'outputs' / 'enhanced_model_*.pkl',
    ]

    for path_pattern in enhanced_paths:
        import glob
        matches = glob.glob(str(path_pattern))
        if matches:
            path = matches[0]
            print(f"   Loading Enhanced XGBoost: {Path(path).name}")
            with open(path, 'rb') as f:
                saved = pickle.load(f)
                models['enhanced_xgb'] = saved['model'] if isinstance(saved, dict) else saved
            break

    # Load NWS XGBoost
    import glob
    nws_models = glob.glob(str(repo_root / 'outputs' / 'nws_*' / 'nws_model_*.pkl'))
    if nws_models:
        path = nws_models[0]
        print(f"   Loading NWS XGBoost: {Path(path).name}")
        with open(path, 'rb') as f:
            saved = pickle.load(f)
            models['nws_xgb'] = saved['model'] if isinstance(saved, dict) else saved

    # Load Transformer
    transformer_path = repo_root / 'experiments' / 'model_17.pt'
    if transformer_path.exists():
        print(f"   Loading Transformer: {transformer_path.name}")
        import torch
        from models.transformer_model import TemporalTransformer

        checkpoint = torch.load(transformer_path, map_location='cpu')

        # Infer model architecture from checkpoint
        d_model = checkpoint['model_state_dict']['input_projection.weight'].shape[0]
        input_dim = checkpoint.get('input_dim', 7)
        config = checkpoint.get('config', {})

        model = TemporalTransformer(
            input_dim=input_dim,
            d_model=d_model,
            nhead=config.get('nhead', 4),
            num_encoder_layers=config.get('num_encoder_layers', 3),
            dim_feedforward=config.get('dim_feedforward', 256),
            dropout=config.get('dropout', 0.1)
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        models['transformer'] = model

    # Load ensemble
    ensemble_path = repo_root / 'ensemble' / 'best_ensemble.pkl'
    if ensemble_path.exists():
        print(f"   Loading Ensemble: {ensemble_path.name}")
        with open(ensemble_path, 'rb') as f:
            models['ensemble'] = pickle.load(f)

    print(f"\n   ✓ Loaded {len(models)} models")
    return models


def make_prediction(models, xgb_features, transformer_seq):
    """
    Run all models and combine via ensemble.

    Returns:
        dict with mu, sigma, and individual model predictions
    """
    print("\n🎯 Generating predictions...")

    predictions = {}

    # XGBoost models
    if 'enhanced_xgb' in models:
        pred = models['enhanced_xgb'].predict(xgb_features)[0]
        predictions['enhanced_xgb'] = pred
        print(f"   Enhanced XGBoost: {pred:.1f}°F")

    if 'nws_xgb' in models:
        pred = models['nws_xgb'].predict(xgb_features)[0]
        predictions['nws_xgb'] = pred
        print(f"   NWS XGBoost:      {pred:.1f}°F")

    # Transformer
    if 'transformer' in models and transformer_seq is not None:
        import torch
        with torch.no_grad():
            # Transpose to (seq_len, batch, features)
            X_tensor = torch.FloatTensor(transformer_seq).transpose(0, 1)
            output = models['transformer'](X_tensor)
            pred = output.squeeze().item()
            predictions['transformer'] = pred
            print(f"   Transformer:      {pred:.1f}°F")

    # Ensemble
    if 'ensemble' in models and len(predictions) > 0:
        print("\n🎲 Running ensemble...")

        # Create predictions DataFrame
        pred_df = pd.DataFrame([predictions])

        # Get ensemble prediction with uncertainty
        mu, sigma = models['ensemble'].predict_dist(pred_df)

        print(f"\n   📊 ENSEMBLE PREDICTION:")
        print(f"      Mean (μ):     {mu[0]:.1f}°F")
        print(f"      Std Dev (σ):  {sigma[0]:.1f}°F")
        print(f"      95% Range:    {mu[0]-2*sigma[0]:.1f}°F - {mu[0]+2*sigma[0]:.1f}°F")

        return {
            'mu': mu[0],
            'sigma': sigma[0],
            'predictions': predictions
        }

    return {'predictions': predictions}


def main():
    print("=" * 80)
    print("ENSEMBLE PREDICTION FOR TODAY")
    print("=" * 80)
    print(f"\nDate: {date.today()}\n")

    # Step 1: Collect data
    today_data = collect_todays_data()

    # Step 2: Prepare features
    xgb_features = prepare_xgboost_features(today_data)
    transformer_seq = prepare_transformer_sequence(today_data['date'])

    # Step 3: Load models
    models = load_models()

    if not models:
        print("\n❌ No models found! Train models first.")
        return

    # Step 4: Make prediction
    result = make_prediction(models, xgb_features, transformer_seq)

    print("\n" + "=" * 80)
    print("✓ PREDICTION COMPLETE!")
    print("=" * 80)

    if 'mu' in result:
        print(f"\n📈 Use this for Kalshi trading:")
        print(f"   Ensemble μ = {result['mu']:.1f}°F")
        print(f"   Ensemble σ = {result['sigma']:.1f}°F")
        print(f"\n   Calculate P(T >= threshold) for each market using these values")

    return result


if __name__ == '__main__':
    main()
