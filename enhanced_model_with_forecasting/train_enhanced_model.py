"""
Train Enhanced NWS Model with Forecasts + Weather Variables


This model DOES uses NWS historical observation data (similar to train_nws_model).
This model ALSO uses weather variables such as (dwpf min/max/mean, sknt mean/max, relh_mean, p0li_sum).
This model ALSO uses forecast data from OpenMETEO (not NOAA. can use NOAA and others as well).

Usage:
    python train_enhanced_model.py

Output:
    outputs/enhanced_model_{timestamp}.pkl - Trained XGBoost model
    outputs/enhanced_importance_{timestamp}.csv - Feature importance rankings
    outputs/enhanced_predictions_{timestamp}.csv - Test set predictions with errors
"""
import pandas as pd
import numpy as np
import os
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import sys

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from models.xgboost_model import XGBoostModel


def train_enhanced_model():
    """Train enhanced model with forecasts and weather variables."""

    print("=" * 80)
    print("ENHANCED NWS MODEL TRAINING")
    print("(With Forecasts + Weather Variables)")
    print("=" * 80)

    os.makedirs('outputs', exist_ok=True)

    # ================================================================
    # STEP 1: Load Enhanced Training Data
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 1: Loading Enhanced Training Data")
    print("=" * 80)

    data_file = 'data/enhanced_training_data.csv'
    if not os.path.exists(data_file):
        print(f"\n✗ Error: Enhanced training data not found: {data_file}")
        print("Please run: python collect_enhanced_training_data.py")
        return

    print(f"\nLoading: {data_file}")
    df = pd.read_csv(data_file)
    print(f"  Loaded {len(df):,} days")
    print(f"  Columns: {len(df.columns)}")

    # ================================================================
    # STEP 2: Define Enhanced Feature Set
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 2: Defining Enhanced Features")
    print("=" * 80)

    # Base temperature features
    feature_cols = [
        'temp_max_so_far',
        'temp_min_morning',
        'temp_mean_morning',
        'temp_std_morning',
        'temp_trend',
        'num_obs_morning',
    ]

    # Weather variable features (if available)
    weather_features = []
    for feat in ['dwpf_mean', 'dwpf_min', 'dwpf_max',
                 'sknt_mean', 'sknt_max',
                 'relh_mean',
                 'p01i_sum']:
        if feat in df.columns:
            weather_features.append(feat)

    # Forecast features (if available)
    # GFS Seamless forecasts
    gfs_forecast_features = [
        'forecast_gfs_seamless_high', 'forecast_gfs_seamless_low',
        'forecast_gfs_seamless_precip',
        'forecast_gfs_seamless_weather_code', 'forecast_gfs_seamless_wind'
    ]
    # ICON Seamless forecasts
    icon_forecast_features = [
        'forecast_icon_seamless_high', 'forecast_icon_seamless_low',
        'forecast_icon_seamless_precip',
        'forecast_icon_seamless_weather_code', 'forecast_icon_seamless_wind'
    ]
    # GEM Seamless forecasts
    gem_forecast_features = [
        'forecast_gem_seamless_high', 'forecast_gem_seamless_low',
        'forecast_gem_seamless_precip',
        'forecast_gem_seamless_weather_code', 'forecast_gem_seamless_wind'
    ]
    # Ensemble forecast features
    ensemble_forecast_features = [
        'forecast_ensemble_high_mean', 'forecast_ensemble_high_std',
        'forecast_ensemble_low_mean', 'forecast_ensemble_low_std'
    ]

    # Combine all forecast features and check which are available
    all_forecast_features = (gfs_forecast_features + icon_forecast_features +
                            gem_forecast_features + ensemble_forecast_features)
    forecast_features = [f for f in all_forecast_features if f in df.columns]

    # Seasonal features
    seasonal_features = []
    for feat in ['day_of_year', 'month', 'day_of_week',
                 'day_of_year_sin', 'day_of_year_cos',
                 'month_sin', 'month_cos']:
        if feat in df.columns:
            seasonal_features.append(feat)

    # Lag features
    lag_features = []
    for feat in ['tmax_lag_1d', 'tmax_lag_2d', 'tmax_lag_3d']:
        if feat in df.columns:
            lag_features.append(feat)

    # Combine all features
    all_features = feature_cols + weather_features + forecast_features + seasonal_features + lag_features
    available_features = [f for f in all_features if f in df.columns]

    print(f"\nFeature breakdown:")
    print(f"  Temperature features: {len(feature_cols)}")
    print(f"  Weather variables: {len(weather_features)}")
    if weather_features:
        for f in weather_features:
            print(f"    ✓ {f}")
    print(f"  Forecast features: {len(forecast_features)}")
    if forecast_features:
        # Show by model type
        gfs_count = sum(1 for f in forecast_features if 'gfs' in f)
        icon_count = sum(1 for f in forecast_features if 'icon' in f)
        gem_count = sum(1 for f in forecast_features if 'gem' in f)
        ensemble_count = sum(1 for f in forecast_features if 'ensemble' in f)
        print(f"    GFS Seamless: {gfs_count}")
        print(f"    ICON Seamless: {icon_count}")
        print(f"    GEM Seamless: {gem_count}")
        print(f"    Ensemble: {ensemble_count}")
    print(f"  Seasonal features: {len(seasonal_features)}")
    print(f"  Lag features: {len(lag_features)}")
    print(f"\nTotal features: {len(available_features)}")

    target_col = 'TMAX'

    # ================================================================
    # STEP 3: Prepare Data
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 3: Preparing Data")
    print("=" * 80)

    X = df[available_features].copy()
    y = df[target_col].copy()
    dates = df['date'].copy()

    print(f"\nInitial data shape: {X.shape}")

    # Check missing values
    missing_X = X.isna().sum()
    if missing_X.sum() > 0:
        print("\nMissing values in features:")
        for col in missing_X[missing_X > 0].index:
            pct = 100 * missing_X[col] / len(X)
            print(f"  {col}: {missing_X[col]} ({pct:.1f}%)")

    # Remove rows with missing values
    valid_mask = ~(X.isna().any(axis=1) | y.isna())
    X = X[valid_mask]
    y = y[valid_mask]
    dates = dates[valid_mask]

    print(f"\nAfter removing missing values: {X.shape}")
    print(f"  Removed {(~valid_mask).sum()} rows")

    # ================================================================
    # STEP 4: Train/Test Split
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Creating Train/Test Split")
    print("=" * 80)

    split_idx = int(len(X) * 0.8)

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    dates_train, dates_test = dates[:split_idx], dates[split_idx:]

    print(f"\nTrain set: {len(X_train):,} days")
    print(f"  Date range: {dates_train.iloc[0]} to {dates_train.iloc[-1]}")
    print(f"\nTest set: {len(X_test):,} days")
    print(f"  Date range: {dates_test.iloc[0]} to {dates_test.iloc[-1]}")

    # ================================================================
    # STEP 5: Train Model
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 5: Training Enhanced XGBoost Model")
    print("=" * 80)

    model = XGBoostModel()
    model.train(X_train, y_train)
    print("✓ Training complete!")

    # ================================================================
    # STEP 6: Evaluate
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 6: Evaluating Performance")
    print("=" * 80)

    y_pred_test = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    r2 = r2_score(y_test, y_pred_test)

    print(f"\nTest Set Performance:")
    print(f"  MAE:  {mae:.2f}°F")
    print(f"  RMSE: {rmse:.2f}°F")
    print(f"  R²:   {r2:.4f}")

    # Compare to baseline
    print(f"\n📊 Performance Comparison:")
    print(f"  Baseline (temp only):     MAE 2.65°F")
    print(f"  Enhanced (forecasts+wx):  MAE {mae:.2f}°F")
    improvement = ((2.65 - mae) / 2.65) * 100
    print(f"  Improvement:              {improvement:+.1f}%")

    # ================================================================
    # STEP 7: Feature Importance
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 7: Feature Importance")
    print("=" * 80)

    importance_df = model.get_feature_importance(top_n=15)
    print("\nTop 15 Features:")
    print(importance_df.to_string(index=False))

    # ================================================================
    # STEP 8: Save Results
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 8: Saving Results")
    print("=" * 80)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_file = f'outputs/{timestamp}/enhanced_predictions_w_accurate_forecasts_model_{timestamp}.pkl'
    model.save_model(model_file)
    print(f"\n✓ Model saved: {model_file}")

    importance_file = f'outputs/{timestamp}/enhanced_predictions_w_accurate_forecasts_importance_{timestamp}.csv'
    importance_df.to_csv(importance_file, index=False)
    print(f"✓ Feature importance saved: {importance_file}")

    predictions_df = pd.DataFrame({
        'date': dates_test.values,
        'actual_high': y_test.values,
        'predicted_high': y_pred_test,
        'error': y_pred_test - y_test.values,
        'abs_error': np.abs(y_pred_test - y_test.values)
    })
    predictions_file = f'outputs/{timestamp}/enhanced_predictions_w_accurate_forecasts_predicts_{timestamp}.csv'
    predictions_df.to_csv(predictions_file, index=False)
    print(f"✓ Predictions saved: {predictions_file}")

    # ================================================================
    # STEP 9: Summary
    # ================================================================
    print("\n" + "=" * 80)
    print("✓ ENHANCED MODEL TRAINING COMPLETE!")
    print("=" * 80)

    print(f"\n🎯 Final Results:")
    print(f"   Test MAE:    {mae:.2f}°F")
    print(f"   Improvement: {improvement:+.1f}% over baseline")

    if forecast_features:
        print(f"\n✅ Forecast features used: {len(forecast_features)}")
    if weather_features:
        print(f"✅ Weather features used: {len(weather_features)}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    try:
        train_enhanced_model()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
