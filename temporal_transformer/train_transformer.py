"""
Train Temporal Transformer Model

Trains a transformer model on time series sequences and compares
performance against the XGBoost baseline.

Usage:
    python train_transformer.py
"""
import pandas as pd
import numpy as np
import os
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch

from models.transformer_model import WeatherTransformerModel
from prepare_transformer_data import TransformerDataPrep


def train_transformer_model():
    """Train and evaluate temporal transformer model."""

    print("=" * 80)
    print("TEMPORAL TRANSFORMER MODEL TRAINING")
    print("=" * 80)

    os.makedirs('outputs', exist_ok=True)

    # Check for GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🖥️  Using device: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # ================================================================
    # STEP 1: Load Data
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 1: Loading Data")
    print("=" * 80)

    timeseries_file = 'data/kden_timeseries_3yr.csv'
    daily_file = 'data/raw_weather_data.csv'

    if not os.path.exists(timeseries_file):
        print(f"\n✗ Error: Time series data not found: {timeseries_file}")
        print("Please run: python collect_and_prepare_nws_data.py")
        return

    if not os.path.exists(daily_file):
        print(f"\n✗ Error: Daily data not found: {daily_file}")
        print("Please run: python collect_data.py --years 30")
        return

    print(f"\nLoading time series: {timeseries_file}")
    df_ts = pd.read_csv(timeseries_file)
    df_ts['valid'] = pd.to_datetime(df_ts['valid'])
    print(f"  {len(df_ts):,} observations")

    print(f"\nLoading daily highs: {daily_file}")
    df_daily = pd.read_csv(daily_file)
    print(f"  {len(df_daily):,} days")

    # ================================================================
    # STEP 2: Prepare Sequences
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 2: Preparing Transformer Sequences")
    print("=" * 80)

    # Define features to use
    feature_columns = [
        'tmpf',      # Temperature
        'dwpf',      # Dewpoint
        'sknt',      # Wind speed
        'relh',      # Relative humidity
        'hour_sin',  # Time of day (cyclical)
        'hour_cos'
    ]

    # Add p01i if available
    if 'p01i' in df_ts.columns:
        feature_columns.append('p01i')  # Precipitation

    print("\nSequence configuration:")
    print("  Using observations from 0:00 to 12:00 (12 hours)")
    print("  This gives the model morning observations to predict daily high")

    prep = TransformerDataPrep(
        sequence_hours=12,
        start_hour=0,
        feature_columns=feature_columns
    )

    X, y, metadata = prep.create_sequences(df_ts, df_daily)

    print(f"\n✓ Sequences created: {X.shape}")

    # ================================================================
    # STEP 3: Train/Test Split
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 3: Creating Train/Val/Test Split")
    print("=" * 80)

    # Time-based split (important for temporal data!)
    n_samples = len(X)
    train_end = int(0.7 * n_samples)
    val_end = int(0.85 * n_samples)

    X_train = X[:train_end]
    y_train = y[:train_end]
    dates_train = metadata['date'][:train_end]

    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]
    dates_val = metadata['date'][train_end:val_end]

    X_test = X[val_end:]
    y_test = y[val_end:]
    dates_test = metadata['date'][val_end:]

    print(f"\nTrain set: {len(X_train):,} sequences")
    print(f"  Date range: {dates_train.iloc[0]} to {dates_train.iloc[-1]}")

    print(f"\nValidation set: {len(X_val):,} sequences")
    print(f"  Date range: {dates_val.iloc[0]} to {dates_val.iloc[-1]}")

    print(f"\nTest set: {len(X_test):,} sequences")
    print(f"  Date range: {dates_test.iloc[0]} to {dates_test.iloc[-1]}")

    # ================================================================
    # STEP 4: Train Transformer
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Training Temporal Transformer")
    print("=" * 80)

    print("\nModel architecture:")
    print("  Input dim:        ", X.shape[2], "features")
    print("  Sequence length:  ", X.shape[1], "timesteps")
    print("  Model dimension:  64")
    print("  Attention heads:  4")
    print("  Encoder layers:   3")
    print("  Dropout:          0.1")

    model = WeatherTransformerModel(
        input_dim=X.shape[2],
        d_model=64,
        nhead=4,
        num_encoder_layers=3,
        dim_feedforward=256,
        dropout=0.1,
        learning_rate=0.001,
        device=device
    )

    print("\nTraining for 100 epochs...")
    print("(This may take 5-10 minutes depending on your hardware)")

    model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=100,
        batch_size=32,
        verbose=True
    )

    # ================================================================
    # STEP 5: Evaluate
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 5: Evaluating Performance")
    print("=" * 80)

    # Predict on test set
    y_pred_test = model.predict(X_test)

    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    r2 = r2_score(y_test, y_pred_test)

    errors = y_pred_test - y_test
    mean_error = np.mean(errors)
    underestimate = (errors < 0).sum()
    overestimate = (errors > 0).sum()

    print(f"\nTest Set Performance:")
    print(f"  MAE:  {mae:.2f}°F")
    print(f"  RMSE: {rmse:.2f}°F")
    print(f"  R²:   {r2:.4f}")
    print(f"  Mean Error: {mean_error:+.2f}°F")
    print(f"  Underestimates: {underestimate} ({100*underestimate/len(y_test):.1f}%)")
    print(f"  Overestimates:  {overestimate} ({100*overestimate/len(y_test):.1f}%)")

    # ================================================================
    # STEP 6: Compare with Baselines
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 6: Performance Comparison")
    print("=" * 80)

    print(f"\n📊 Model Comparison:")
    print(f"  Partner's XGBoost (historical):  MAE 4.76°F")
    print(f"  Your XGBoost (NWS time series):  MAE 2.65°F")
    print(f"  Enhanced XGBoost (forecasts+wx): MAE 2.04°F")
    print(f"  Temporal Transformer:             MAE {mae:.2f}°F")

    # Calculate improvements
    vs_partner = ((4.76 - mae) / 4.76) * 100
    vs_nws = ((2.65 - mae) / 2.65) * 100
    vs_enhanced = ((2.04 - mae) / 2.04) * 100

    print(f"\n  Improvement vs Partner's model:  {vs_partner:+.1f}%")
    print(f"  Improvement vs NWS XGBoost:      {vs_nws:+.1f}%")
    print(f"  Improvement vs Enhanced XGBoost: {vs_enhanced:+.1f}%")

    # ================================================================
    # STEP 7: Save Results
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 7: Saving Results")
    print("=" * 80)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save model
    model_file = f'outputs/transformer_model_{timestamp}.pt'
    model.save_model(model_file)

    # Save predictions
    predictions_df = pd.DataFrame({
        'date': dates_test.values,
        'actual_high': y_test,
        'predicted_high': y_pred_test,
        'error': y_pred_test - y_test,
        'abs_error': np.abs(y_pred_test - y_test)
    })
    predictions_file = f'outputs/transformer_predictions_{timestamp}.csv'
    predictions_df.to_csv(predictions_file, index=False)
    print(f"\n✓ Predictions saved: {predictions_file}")

    # Save metrics
    metrics = {
        'Model': 'Temporal Transformer',
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2,
        'Mean_Error': mean_error,
        'Underestimates': underestimate,
        'Overestimates': overestimate,
        'N_Test': len(y_test),
        'Sequence_Hours': 12,
        'Features': len(feature_columns)
    }
    metrics_df = pd.DataFrame([metrics])
    metrics_file = f'outputs/transformer_metrics_{timestamp}.csv'
    metrics_df.to_csv(metrics_file, index=False)
    print(f"✓ Metrics saved: {metrics_file}")

    # ================================================================
    # STEP 8: Summary
    # ================================================================
    print("\n" + "=" * 80)
    print("✓ TRANSFORMER TRAINING COMPLETE!")
    print("=" * 80)

    print(f"\n🎯 Final Results:")
    print(f"   Test MAE:  {mae:.2f}°F")
    print(f"   Test RMSE: {rmse:.2f}°F")
    print(f"   Test R²:   {r2:.4f}")

    if mae < 2.04:
        print(f"\n🏆 Transformer BEATS enhanced XGBoost!")
        print(f"   Improvement: {abs(vs_enhanced):.1f}%")
    elif mae < 2.65:
        print(f"\n✅ Transformer beats NWS XGBoost!")
        print(f"   But enhanced XGBoost is still better by {-vs_enhanced:.1f}%")
    else:
        print(f"\n📊 XGBoost models still perform better")
        print(f"   Consider: Longer sequences, more features, or ensemble")

    print("\n💡 Next Steps:")
    print("   1. Analyze predictions to see where transformer excels")
    print("   2. Try different sequence lengths (6, 18, 24 hours)")
    print("   3. Add forecast data as additional features")
    print("   4. Create ensemble: (Transformer + XGBoost) / 2")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    try:
        train_transformer_model()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
