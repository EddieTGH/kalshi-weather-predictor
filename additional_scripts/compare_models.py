"""
Compare XGBoost Model Against Baselines

This script loads a pre-trained XGBoost model and compares it against
two baseline models on the test set:
1. Baseline 1: Historical average for same day
2. Baseline 2: 7-day moving average

Usage:
    python compare_models.py --model results/20251123_191715/XGBoost.pkl
"""

import pandas as pd
import numpy as np
import argparse
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from feature_engineering import FeatureEngineer
from models.xgboost_model import XGBoostModel
from train import BaselineModel1, BaselineModel2


def compare_models_standalone(
    model_path: str,
    data_path: str = "data/raw_weather_data.csv",
    test_start_year: int = 2020,
    output_dir: str = None
):
    """
    Compare XGBoost model against baseline models.

    Args:
        model_path: Path to trained XGBoost model (.pkl file)
        data_path: Path to raw weather data CSV
        test_start_year: First year of test data
        output_dir: Directory to save comparison results (default: same as model)
    """
    print("=" * 70)
    print("MODEL COMPARISON ON TEST SET")
    print("=" * 70)

    # Determine output directory
    if output_dir is None:
        output_dir = os.path.dirname(model_path)

    # 1. Load and split data
    print(f"\n1. Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year

    train_df = df[df['year'] < test_start_year].copy()
    test_df = df[df['year'] >= test_start_year].copy()

    print(f"   Train: {len(train_df)} rows")
    print(f"   Test:  {len(test_df)} rows")

    # 2. Feature engineering for XGBoost
    print("\n2. Running feature engineering for XGBoost...")
    fe = FeatureEngineer(target_column='TMAX')
    train_features = fe.fit_transform(train_df)
    test_features = fe.transform(test_df)
    X_test, y_test = fe.get_feature_matrix(test_features)

    # Filter test_df to only include rows that survived feature engineering
    # (some rows may have been dropped due to null TMAX)
    test_dates = test_features[test_features['TMAX'].notna()]['date'].values
    test_df_filtered = test_df[test_df['date'].isin(test_dates)].copy()

    print(f"   Test samples: {len(X_test)}")
    print(f"   Test samples after filtering nulls: {len(test_df_filtered)}")

    # 3. Load XGBoost model
    print(f"\n3. Loading XGBoost model from: {model_path}")
    xgb_model = XGBoostModel()
    xgb_model.load_model(model_path)

    # Evaluate all models
    results = []

    # === XGBoost ===
    print("\n4. Evaluating XGBoost model...")
    y_pred_xgb = xgb_model.predict(X_test)

    mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
    rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
    r2_xgb = r2_score(y_test, y_pred_xgb)
    underestimate_xgb = np.sum(y_pred_xgb < y_test)
    overestimate_xgb = np.sum(y_pred_xgb > y_test)

    results.append({
        'Model': 'XGBoost',
        'MAE': mae_xgb,
        'RMSE': rmse_xgb,
        'R2': r2_xgb,
        'Underestimate_Count': underestimate_xgb,
        'Overestimate_Count': overestimate_xgb
    })

    print(f"   MAE:  {mae_xgb:.3f}°F")
    print(f"   RMSE: {rmse_xgb:.3f}°F")
    print(f"   R²:   {r2_xgb:.3f}")
    print(f"   Underestimates: {underestimate_xgb} ({100*underestimate_xgb/len(y_test):.1f}%)")
    print(f"   Overestimates:  {overestimate_xgb} ({100*overestimate_xgb/len(y_test):.1f}%)")

    # === Baseline 1: Historical Average ===
    print("\n5. Evaluating Baseline 1 (Historical Average)...")
    baseline1 = BaselineModel1()
    baseline1.fit(train_df)
    y_pred_b1 = baseline1.predict(test_df_filtered)

    mae_b1 = mean_absolute_error(y_test, y_pred_b1)
    rmse_b1 = np.sqrt(mean_squared_error(y_test, y_pred_b1))
    r2_b1 = r2_score(y_test, y_pred_b1)
    underestimate_b1 = np.sum(y_pred_b1 < y_test)
    overestimate_b1 = np.sum(y_pred_b1 > y_test)

    results.append({
        'Model': 'Baseline1_HistoricalAvg',
        'MAE': mae_b1,
        'RMSE': rmse_b1,
        'R2': r2_b1,
        'Underestimate_Count': underestimate_b1,
        'Overestimate_Count': overestimate_b1
    })

    print(f"   MAE:  {mae_b1:.3f}°F")
    print(f"   RMSE: {rmse_b1:.3f}°F")
    print(f"   R²:   {r2_b1:.3f}")
    print(f"   Underestimates: {underestimate_b1} ({100*underestimate_b1/len(y_test):.1f}%)")
    print(f"   Overestimates:  {overestimate_b1} ({100*overestimate_b1/len(y_test):.1f}%)")

    # === Baseline 2: 7-Day Average ===
    print("\n6. Evaluating Baseline 2 (7-Day Moving Average)...")
    baseline2 = BaselineModel2()
    baseline2.fit(train_df)
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    y_pred_b2 = baseline2.predict(test_df_filtered, full_df=full_df)

    mae_b2 = mean_absolute_error(y_test, y_pred_b2)
    rmse_b2 = np.sqrt(mean_squared_error(y_test, y_pred_b2))
    r2_b2 = r2_score(y_test, y_pred_b2)
    underestimate_b2 = np.sum(y_pred_b2 < y_test)
    overestimate_b2 = np.sum(y_pred_b2 > y_test)

    results.append({
        'Model': 'Baseline2_7DayAvg',
        'MAE': mae_b2,
        'RMSE': rmse_b2,
        'R2': r2_b2,
        'Underestimate_Count': underestimate_b2,
        'Overestimate_Count': overestimate_b2
    })

    print(f"   MAE:  {mae_b2:.3f}°F")
    print(f"   RMSE: {rmse_b2:.3f}°F")
    print(f"   R²:   {r2_b2:.3f}")
    print(f"   Underestimates: {underestimate_b2} ({100*underestimate_b2/len(y_test):.1f}%)")
    print(f"   Overestimates:  {overestimate_b2} ({100*overestimate_b2/len(y_test):.1f}%)")

    # Create comparison dataframe
    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df.sort_values('RMSE').reset_index(drop=True)

    # Save to CSV
    comparison_path = os.path.join(output_dir, "model_comparison.csv")
    comparison_df.to_csv(comparison_path, index=False)

    # Print summary table
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    print("\nRanked by RMSE (lower is better):\n")
    print(comparison_df.to_string(index=False))

    print(f"\n✓ Model comparison saved to: {comparison_path}")

    # Calculate improvement percentages
    print("\n" + "=" * 70)
    print("XGBoost IMPROVEMENT OVER BASELINES")
    print("=" * 70)

    for baseline in ['Baseline1_HistoricalAvg', 'Baseline2_7DayAvg']:
        baseline_row = comparison_df[comparison_df['Model'] == baseline].iloc[0]
        xgb_row = comparison_df[comparison_df['Model'] == 'XGBoost'].iloc[0]

        mae_improvement = ((baseline_row['MAE'] - xgb_row['MAE']) / baseline_row['MAE']) * 100
        rmse_improvement = ((baseline_row['RMSE'] - xgb_row['RMSE']) / baseline_row['RMSE']) * 100
        r2_improvement = ((xgb_row['R2'] - baseline_row['R2']) / abs(baseline_row['R2'])) * 100

        print(f"\nvs. {baseline}:")
        print(f"  MAE improvement:  {mae_improvement:+.1f}%")
        print(f"  RMSE improvement: {rmse_improvement:+.1f}%")
        print(f"  R² improvement:   {r2_improvement:+.1f}%")

    print("\n" + "=" * 70)
    print("✓ COMPARISON COMPLETE!")
    print("=" * 70)


def main():
    """Main entry point for model comparison script."""
    parser = argparse.ArgumentParser(
        description="Compare XGBoost model against baseline models"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained XGBoost model (.pkl file)"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/raw_weather_data.csv",
        help="Path to raw weather data CSV (default: data/raw_weather_data.csv)"
    )
    parser.add_argument(
        "--test-start-year",
        type=int,
        default=2020,
        help="First year of test data (default: 2020)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for comparison results (default: same as model)"
    )

    args = parser.parse_args()

    # Validate model path
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        return

    # Run comparison
    compare_models_standalone(
        model_path=args.model,
        data_path=args.data,
        test_start_year=args.test_start_year,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
