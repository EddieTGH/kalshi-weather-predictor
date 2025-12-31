"""
Train Enhanced NWS Model with Forecasts + Weather Variables


This model DOES uses NWS historical observation data (similar to train_nws_model).
This model ALSO uses weather variables such as (dwpf min/max/mean, sknt mean/max, relh_mean, p0li_sum).
This model ALSO uses forecast data from OpenMETEO (not NOAA. can use NOAA and others as well).

Usage:
    python train_enhanced_model.py --cutoff_hour 12
    python train_enhanced_model.py --cutoff_hour 9
    python train_enhanced_model.py --cutoff_hour 7

Output:
    outputs/{timestamp}_{cutoff}hr/enhanced_model_{timestamp}.pkl - Trained XGBoost model
    outputs/{timestamp}_{cutoff}hr/enhanced_importance_{timestamp}.csv - Feature importance rankings
    outputs/{timestamp}_{cutoff}hr/enhanced_predictions_{timestamp}.csv - Test set predictions with errors
"""
import pandas as pd
import numpy as np
import os
import argparse
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import sys

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from models.xgboost_model import XGBoostModel


def train_enhanced_model(cutoff_hour=12):
    """
    Train enhanced model with forecasts and weather variables.

    Args:
        cutoff_hour: Hour cutoff used for training data (7, 9, or 12)
    """

    print("=" * 80)
    print("ENHANCED NWS MODEL TRAINING")
    print("(With Forecasts + Weather Variables + Advanced Intraday Features)")
    print(f"Cutoff Hour: {cutoff_hour}:00 Mountain Time")
    print("=" * 80)

    os.makedirs('outputs', exist_ok=True)

    # ================================================================
    # STEP 1: Load Enhanced Training Data
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 1: Loading Enhanced Training Data")
    print("=" * 80)

    data_file = f'data/cutoff_{cutoff_hour:02d}hr/enhanced_training_data_cutoff_{cutoff_hour:02d}hr.csv'
    if not os.path.exists(data_file):
        print(f"\n✗ Error: Enhanced training data not found: {data_file}")
        print(f"Please run: python collect_enhanced_training_data.py --cutoff_hour {cutoff_hour}")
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

    # Base temperature features (6 features)
    feature_cols = [
        'temp_max_so_far',
        'temp_min_morning',
        'temp_mean_morning',
        'temp_std_morning',
        'temp_trend',
        'num_obs_morning',
    ]

    # Advanced intraday features (26 features)
    advanced_intraday_features = [
        # Timing & peak analysis (3)
        'temp_max_time', 'time_since_max', 'temp_at_cutoff',
        # Recent momentum (4)
        'temp_mean_last_30min', 'temp_mean_last_60min',
        'temp_change_last_30min', 'temp_change_last_60min',
        # Warming rates & acceleration (4)
        'warming_rate_6to9am', 'warming_rate_9to12pm',
        'warming_acceleration', 'max_hourly_warming_rate',
        # Temperature trajectory (3)
        'is_still_rising', 'temp_slope_recent', 'temp_curvature',
        # Morning phase analysis (4)
        'temp_mean_6to9am', 'temp_mean_9to12pm',
        'temp_range_6to9am', 'temp_range_9to12pm',
        # Volatility (3)
        'temp_std_last_60min', 'temp_coefficient_variation', 'num_temp_increases',
        # Hourly snapshots (6)
        'temp_at_6am', 'temp_at_7am', 'temp_at_8am',
        'temp_at_9am', 'temp_at_10am', 'temp_at_11am',
    ]

    # Filter to only include advanced features that exist in the data
    available_advanced_features = [f for f in advanced_intraday_features if f in df.columns]

    # Combine base + advanced features
    feature_cols = feature_cols + available_advanced_features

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
    print(f"  Basic temperature features: 6")
    print(f"  Advanced intraday features: {len(available_advanced_features)}")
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

    # Remove features with 100% missing values (impossible for this cutoff hour)
    features_to_drop = []
    for col in X.columns:
        if X[col].isna().sum() == len(X):
            features_to_drop.append(col)

    if features_to_drop:
        print(f"\nRemoving {len(features_to_drop)} features with 100% missing values (impossible for {cutoff_hour}hr cutoff):")
        for feat in features_to_drop:
            print(f"  ✗ {feat}")
        X = X.drop(columns=features_to_drop)
        available_features = [f for f in available_features if f not in features_to_drop]

    # Only remove rows with missing TARGET (TMAX)
    # XGBoost handles missing values in features natively
    valid_mask = y.notna()
    X = X[valid_mask]
    y = y[valid_mask]
    dates = dates[valid_mask]

    if (~valid_mask).sum() > 0:
        print(f"\nRemoved {(~valid_mask).sum()} rows with missing target (TMAX)")

    print(f"\nFinal data shape: {X.shape}")
    print(f"  Features: {len(available_features)}")
    print(f"  Rows: {len(X):,}")

    # Report on remaining missing values
    missing_X_final = X.isna().sum()
    if missing_X_final.sum() > 0:
        rows_with_any_missing = X.isna().any(axis=1).sum()
        pct_rows_missing = 100 * rows_with_any_missing / len(X)
        print(f"\n✓ Keeping {rows_with_any_missing:,} rows ({pct_rows_missing:.1f}%) with some missing features")
        print(f"  XGBoost handles missing values natively")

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
    output_dir = f'outputs/{timestamp}_{cutoff_hour:02d}hr'
    os.makedirs(output_dir, exist_ok=True)

    model_file = f'{output_dir}/enhanced_predictions_w_accurate_forecasts_model_{timestamp}.pkl'
    model.save_model(model_file)
    print(f"\n✓ Model saved: {model_file}")

    importance_file = f'{output_dir}/enhanced_predictions_w_accurate_forecasts_importance_{timestamp}.csv'
    importance_df.to_csv(importance_file, index=False)
    print(f"✓ Feature importance saved: {importance_file}")

    predictions_df = pd.DataFrame({
        'date': dates_test.values,
        'actual_high': y_test.values,
        'predicted_high': y_pred_test,
        'error': y_pred_test - y_test.values,
        'abs_error': np.abs(y_pred_test - y_test.values)
    })
    predictions_file = f'{output_dir}/enhanced_predictions_w_accurate_forecasts_predicts_{timestamp}.csv'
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
    parser = argparse.ArgumentParser(
        description='Train enhanced model with configurable cutoff hour',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_enhanced_model.py --cutoff_hour 12
  python train_enhanced_model.py --cutoff_hour 9
  python train_enhanced_model.py --cutoff_hour 7

Output:
  outputs/{timestamp}_{cutoff}hr/ - Directory containing model, importance, and predictions
        """
    )
    parser.add_argument(
        '--cutoff_hour',
        type=int,
        default=12,
        choices=[7, 9, 11, 12, 13],
        metavar='HOUR',
        help='Hour of day (7, 9, 11, 12, 13) for cutoff. Must match data collection cutoff. Default: 12'
    )

    args = parser.parse_args()

    try:
        train_enhanced_model(cutoff_hour=args.cutoff_hour)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
