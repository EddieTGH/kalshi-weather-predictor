"""
Generate Test Set Predictions CSV

This script loads a trained model and generates a CSV file showing:
- Date
- Actual TMAX
- Predicted TMAX
- Delta (error)

Usage:
    python generate_test_predictions.py --model results/20251123_191715/XGBoost.pkl
"""

import pandas as pd
import numpy as np
import argparse
import os
from feature_engineering import FeatureEngineer
from models.xgboost_model import XGBoostModel


def generate_predictions_csv(
    model_path: str,
    data_path: str = "data/raw_weather_data.csv",
    test_start_year: int = 2020,
    output_path: str = None
):
    """
    Generate CSV with test set predictions.

    Args:
        model_path: Path to trained model (.pkl file)
        data_path: Path to raw weather data CSV
        test_start_year: First year of test data
        output_path: Where to save predictions CSV (default: same dir as model)
    """
    print("="*60)
    print("GENERATING TEST SET PREDICTIONS CSV")
    print("="*60)

    # Determine output path
    if output_path is None:
        model_dir = os.path.dirname(model_path)
        output_path = os.path.join(model_dir, "test_predictions.csv")

    # 1. Load raw data
    print(f"\n1. Loading raw data from: {data_path}")
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year

    # 2. Split into train and test (same as training pipeline)
    print(f"2. Splitting data (test starts from {test_start_year})...")
    train_df = df[df['year'] < test_start_year].copy()
    test_df = df[df['year'] >= test_start_year].copy()

    print(f"   Train: {len(train_df)} rows")
    print(f"   Test:  {len(test_df)} rows")

    # 3. Feature engineering
    print("\n3. Running feature engineering...")
    fe = FeatureEngineer(target_column='TMAX')

    # Fit on training data (to learn imputation values)
    print("   Fitting on training data...")
    train_features = fe.fit_transform(train_df)

    # Transform test data
    print("   Transforming test data...")
    test_features = fe.transform(test_df)

    # Get feature matrices
    X_test, y_test = fe.get_feature_matrix(test_features)

    # Keep dates for output
    test_dates = test_features[test_features['TMAX'].notna()]['date'].reset_index(drop=True)

    print(f"   Test samples after preprocessing: {len(X_test)}")

    # 4. Load trained model
    print(f"\n4. Loading trained model from: {model_path}")
    model = XGBoostModel()
    model.load_model(model_path)

    # 5. Make predictions
    print("\n5. Generating predictions...")
    y_pred = model.predict(X_test)

    # 6. Create results dataframe
    print("\n6. Creating predictions CSV...")
    results = pd.DataFrame({
        'date': test_dates,
        'actual_TMAX': y_test.values,
        'predicted_TMAX': y_pred,
        'delta': y_pred - y_test.values
    })

    # Add absolute delta and year for easier analysis
    results['abs_delta'] = results['delta'].abs()
    results['year'] = results['date'].dt.year

    # Sort by date
    results = results.sort_values('date').reset_index(drop=True)

    # Save to CSV (without year column in final output)
    results[['date', 'actual_TMAX', 'predicted_TMAX', 'delta', 'abs_delta']].to_csv(output_path, index=False)

    # Also save yearly statistics
    yearly_stats_path = output_path.replace('.csv', '_yearly_stats.csv')

    # Calculate underestimate and overestimate counts
    results['underestimate'] = (results['predicted_TMAX'] < results['actual_TMAX']).astype(int)
    results['overestimate'] = (results['predicted_TMAX'] > results['actual_TMAX']).astype(int)

    yearly_stats = results.groupby('year').agg({
        'delta': ['mean', 'std'],
        'abs_delta': 'mean',
        'actual_TMAX': 'count',
        'underestimate': 'sum',
        'overestimate': 'sum'
    }).round(3)
    yearly_stats.columns = ['mean_error', 'std_error', 'mae', 'num_predictions', 'underestimate_count', 'overestimate_count']
    yearly_stats.to_csv(yearly_stats_path)

    print(f"\n✓ Predictions saved to: {output_path}")
    print(f"✓ Yearly statistics saved to: {yearly_stats_path}")
    print(f"✓ Total predictions: {len(results):,}")

    # Show summary statistics
    print("\n" + "="*60)
    print("PREDICTION SUMMARY STATISTICS")
    print("="*60)
    print(f"\nDate range: {results['date'].min().date()} to {results['date'].max().date()}")
    print(f"\nActual TMAX:")
    print(f"  Min:  {results['actual_TMAX'].min():.1f}°F")
    print(f"  Max:  {results['actual_TMAX'].max():.1f}°F")
    print(f"  Mean: {results['actual_TMAX'].mean():.1f}°F")

    print(f"\nPrediction Error (Delta):")
    print(f"  Mean error:     {results['delta'].mean():.2f}°F")
    print(f"  Mean abs error: {results['abs_delta'].mean():.2f}°F (MAE)")
    print(f"  Std deviation:  {results['delta'].std():.2f}°F")
    print(f"  Max overprediction:  +{results['delta'].max():.2f}°F")
    print(f"  Max underprediction: {results['delta'].min():.2f}°F")

    # Show yearly breakdown
    print("\n" + "="*60)
    print("YEARLY ERROR BREAKDOWN")
    print("="*60)
    print("\nYear | Predictions | Mean Error | MAE   | Std Dev | Under | Over")
    print("-" * 60)
    for year, stats in yearly_stats.iterrows():
        print(f"{year} | {int(stats['num_predictions']):11d} | "
              f"{stats['mean_error']:+9.2f}°F | "
              f"{stats['mae']:5.2f}°F | "
              f"{stats['std_error']:7.2f}°F | "
              f"{int(stats['underestimate_count']):5d} | "
              f"{int(stats['overestimate_count']):4d}")

    # Show worst predictions
    print("\n" + "="*60)
    print("5 WORST PREDICTIONS (Largest Errors)")
    print("="*60)
    worst = results.nlargest(5, 'abs_delta')[['date', 'actual_TMAX', 'predicted_TMAX', 'delta']]
    for _, row in worst.iterrows():
        print(f"{row['date'].date()}: Actual={row['actual_TMAX']:.1f}°F, "
              f"Predicted={row['predicted_TMAX']:.1f}°F, "
              f"Delta={row['delta']:+.1f}°F")

    # Show best predictions
    print("\n" + "="*60)
    print("5 BEST PREDICTIONS (Smallest Errors)")
    print("="*60)
    best = results.nsmallest(5, 'abs_delta')[['date', 'actual_TMAX', 'predicted_TMAX', 'delta']]
    for _, row in best.iterrows():
        print(f"{row['date'].date()}: Actual={row['actual_TMAX']:.1f}°F, "
              f"Predicted={row['predicted_TMAX']:.1f}°F, "
              f"Delta={row['delta']:+.1f}°F")

    print("\n" + "="*60)
    print("✓ COMPLETE!")
    print("="*60)

    return output_path


def main():
    """Main entry point for predictions CSV generation."""
    parser = argparse.ArgumentParser(
        description="Generate CSV showing actual vs predicted TMAX on test set"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained model (.pkl file)"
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
        "--output",
        type=str,
        default=None,
        help="Output CSV path (default: same directory as model)"
    )

    args = parser.parse_args()

    # Validate model path
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        return

    # Generate predictions
    generate_predictions_csv(
        model_path=args.model,
        data_path=args.data,
        test_start_year=args.test_start_year,
        output_path=args.output
    )


if __name__ == "__main__":
    main()
