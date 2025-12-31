"""
Evaluate GFS Forecast Performance on Test Set

This script evaluates how well the raw GFS forecast (forecast_gfs_seamless_high)
performs compared to actual highs on the same test set used for the XGBoost model.

This allows direct comparison:
- XGBoost Enhanced Model performance
- Raw GFS Forecast performance

Usage:
    python evaluate_gfs_forecast.py

Output:
    outputs/{timestamp}/gfs_forecast_predictions_{timestamp}.csv - GFS predictions with errors
"""
import pandas as pd
import numpy as np
import os
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate_gfs_forecast():
    """Evaluate GFS forecast performance on the same test set."""

    print("=" * 80)
    print("GFS FORECAST EVALUATION")
    print("(Raw forecast performance on test set)")
    print("=" * 80)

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

    # ================================================================
    # STEP 2: Check GFS Forecast Availability
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 2: Checking GFS Forecast Data")
    print("=" * 80)

    if 'forecast_gfs_seamless_high' not in df.columns:
        print("\n✗ Error: forecast_gfs_seamless_high column not found!")
        print(f"Available columns: {df.columns.tolist()}")
        return

    # Remove rows with missing GFS forecast or TMAX
    valid_mask = df['forecast_gfs_seamless_high'].notna() & df['TMAX'].notna()
    df_clean = df[valid_mask].copy()

    print(f"\nRows with valid GFS forecast and TMAX: {len(df_clean):,}")
    print(f"  Removed {len(df) - len(df_clean):,} rows with missing values")

    # ================================================================
    # STEP 3: Create Same Train/Test Split as XGBoost Model
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 3: Creating Train/Test Split (80/20)")
    print("=" * 80)

    split_idx = int(len(df_clean) * 0.8)

    df_train = df_clean[:split_idx]
    df_test = df_clean[split_idx:]

    print(f"\nTrain set: {len(df_train):,} days")
    print(f"  Date range: {df_train['date'].iloc[0]} to {df_train['date'].iloc[-1]}")
    print(f"\nTest set: {len(df_test):,} days")
    print(f"  Date range: {df_test['date'].iloc[0]} to {df_test['date'].iloc[-1]}")

    # ================================================================
    # STEP 4: Evaluate GFS Forecast on Test Set
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Evaluating GFS Forecast Performance")
    print("=" * 80)

    y_test = df_test['TMAX'].values
    gfs_forecast = df_test['forecast_gfs_seamless_high'].values
    dates_test = df_test['date'].values

    # Calculate metrics
    mae = mean_absolute_error(y_test, gfs_forecast)
    rmse = np.sqrt(mean_squared_error(y_test, gfs_forecast))
    r2 = r2_score(y_test, gfs_forecast)

    print(f"\nGFS Forecast Performance on Test Set:")
    print(f"  MAE:  {mae:.2f}°F")
    print(f"  RMSE: {rmse:.2f}°F")
    print(f"  R²:   {r2:.4f}")

    # ================================================================
    # STEP 5: Compare to XGBoost Model
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 5: Performance Comparison")
    print("=" * 80)

    # Load XGBoost predictions to get exact MAE
    xgboost_pred_file = 'outputs/20251230_232147/enhanced_predictions_w_accurate_forecasts_predicts_20251230_232147.csv'
    if os.path.exists(xgboost_pred_file):
        xgb_df = pd.read_csv(xgboost_pred_file)
        xgb_mae = xgb_df['abs_error'].mean()

        print(f"\n📊 Model Comparison:")
        print(f"  Raw GFS Forecast:    MAE {mae:.2f}°F")
        print(f"  XGBoost Enhanced:    MAE {xgb_mae:.2f}°F")
        improvement = ((mae - xgb_mae) / mae) * 100
        print(f"  XGBoost Improvement: {improvement:+.1f}% better than GFS alone")
    else:
        print(f"\n📊 Model Comparison:")
        print(f"  Raw GFS Forecast:    MAE {mae:.2f}°F")
        print(f"  (XGBoost predictions file not found for comparison)")

    # ================================================================
    # STEP 6: Save Results
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 6: Saving Results")
    print("=" * 80)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(f'outputs/{timestamp}', exist_ok=True)

    # Create predictions dataframe
    predictions_df = pd.DataFrame({
        'date': dates_test,
        'actual_high': y_test,
        'gfs_forecast_high': gfs_forecast,
        'error': gfs_forecast - y_test,
        'abs_error': np.abs(gfs_forecast - y_test)
    })

    predictions_file = f'outputs/{timestamp}/gfs_forecast_predictions_{timestamp}.csv'
    predictions_df.to_csv(predictions_file, index=False)
    print(f"\n✓ GFS predictions saved: {predictions_file}")

    # ================================================================
    # STEP 7: Error Analysis
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 7: Error Analysis")
    print("=" * 80)

    errors = gfs_forecast - y_test
    abs_errors = np.abs(errors)

    print(f"\nError Statistics:")
    print(f"  Mean Error (bias):  {errors.mean():+.2f}°F")
    print(f"  Median Abs Error:   {np.median(abs_errors):.2f}°F")
    print(f"  Max Error:          {errors.max():+.2f}°F")
    print(f"  Min Error:          {errors.min():+.2f}°F")
    print(f"  Std Dev of Errors:  {errors.std():.2f}°F")

    # Error distribution
    print(f"\nError Distribution:")
    print(f"  Within ±1°F:  {(abs_errors <= 1).sum()} ({100*(abs_errors <= 1).sum()/len(abs_errors):.1f}%)")
    print(f"  Within ±2°F:  {(abs_errors <= 2).sum()} ({100*(abs_errors <= 2).sum()/len(abs_errors):.1f}%)")
    print(f"  Within ±3°F:  {(abs_errors <= 3).sum()} ({100*(abs_errors <= 3).sum()/len(abs_errors):.1f}%)")
    print(f"  Within ±5°F:  {(abs_errors <= 5).sum()} ({100*(abs_errors <= 5).sum()/len(abs_errors):.1f}%)")
    print(f"  Over ±5°F:    {(abs_errors > 5).sum()} ({100*(abs_errors > 5).sum()/len(abs_errors):.1f}%)")

    # Worst predictions
    print(f"\nWorst GFS Predictions (Top 10):")
    worst_idx = abs_errors.argsort()[-10:][::-1]
    for idx in worst_idx[:10]:
        print(f"  {dates_test[idx]}: Actual {y_test[idx]:.0f}°F, GFS {gfs_forecast[idx]:.1f}°F, Error {errors[idx]:+.1f}°F")

    # ================================================================
    # STEP 8: Summary
    # ================================================================
    print("\n" + "=" * 80)
    print("✓ GFS FORECAST EVALUATION COMPLETE!")
    print("=" * 80)

    print(f"\n🎯 Final Results:")
    print(f"   GFS MAE:  {mae:.2f}°F")
    print(f"   GFS RMSE: {rmse:.2f}°F")
    print(f"   GFS R²:   {r2:.4f}")

    if os.path.exists(xgboost_pred_file):
        print(f"\n✅ XGBoost improves upon raw GFS forecast by {improvement:.1f}%")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    try:
        evaluate_gfs_forecast()
    except KeyboardInterrupt:
        print("\n\nEvaluation interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
