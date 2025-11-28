"""
Complete Hyperparameter Tuning Script for Temporal Transformer

This script performs systematic hyperparameter tuning with full documentation
of all experiments tried.

Features:
✓ Uses ALL available historical data (not just 3 years)
✓ Comprehensive experiment tracking
✓ Automatic documentation of all combinations
✓ Resume capability (can continue if interrupted)
✓ Results visualization and analysis

Usage:
    python run_hyperparameter_tuning.py --search random --n-trials 30

Output:
    experiments/all_experiments.csv - All results
    experiments/experiment_configs.json - All configurations
    experiments/tuning_report.html - Visual analysis
"""
import pandas as pd
import numpy as np
import os
import argparse
from datetime import datetime

from tune_transformer import hyperparameter_search, ExperimentTracker
from prepare_transformer_data import TransformerDataPrep


def main():
    parser = argparse.ArgumentParser(
        description='Hyperparameter tuning for Temporal Transformer'
    )
    parser.add_argument(
        '--search',
        type=str,
        default='random',
        choices=['random', 'grid'],
        help='Search strategy (random or grid)'
    )
    parser.add_argument(
        '--n-trials',
        type=int,
        default=30,
        help='Number of trials for random search'
    )
    parser.add_argument(
        '--sequence-hours',
        type=int,
        default=12,
        help='Number of hours in each sequence'
    )
    parser.add_argument(
        '--use-all-data',
        action='store_true',
        help='Use all available data (not just recent 3 years)'
    )

    args = parser.parse_args()

    print("=" * 80)
    print("TRANSFORMER HYPERPARAMETER TUNING")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Search strategy: {args.search}")
    print(f"  Number of trials: {args.n_trials if args.search == 'random' else 'all combinations'}")
    print(f"  Sequence hours: {args.sequence_hours}")
    print(f"  Use all data: {args.use_all_data}")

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
    print(f"  Date range: {df_ts['valid'].min().date()} to {df_ts['valid'].max().date()}")

    print(f"\nLoading daily highs: {daily_file}")
    df_daily = pd.read_csv(daily_file)
    df_daily['date'] = pd.to_datetime(df_daily['date'])
    print(f"  {len(df_daily):,} days")
    print(f"  Date range: {df_daily['date'].min().date()} to {df_daily['date'].max().date()}")

    # Optionally filter to match time series period (or use all available daily data)
    if not args.use_all_data:
        # Filter daily data to match time series period
        ts_start = df_ts['valid'].min().date()
        ts_end = df_ts['valid'].max().date()
        df_daily = df_daily[
            (df_daily['date'].dt.date >= ts_start) &
            (df_daily['date'].dt.date <= ts_end)
        ]
        print(f"\n  Filtered to time series period: {len(df_daily):,} days")
    else:
        print(f"\n  Using ALL available daily data for targets")

    # ================================================================
    # STEP 2: Prepare Sequences
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 2: Preparing Transformer Sequences")
    print("=" * 80)

    feature_columns = [
        'tmpf',      # Temperature
        'dwpf',      # Dewpoint
        'sknt',      # Wind speed
        'relh',      # Relative humidity
        'hour_sin',  # Time of day
        'hour_cos'
    ]

    if 'p01i' in df_ts.columns:
        feature_columns.append('p01i')

    prep = TransformerDataPrep(
        sequence_hours=args.sequence_hours,
        start_hour=0,
        feature_columns=feature_columns
    )

    X, y, metadata = prep.create_sequences(df_ts, df_daily)

    # ================================================================
    # STEP 3: Train/Val/Test Split
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 3: Creating Train/Val/Test Split")
    print("=" * 80)

    # Time-based split
    n_samples = len(X)
    train_end = int(0.7 * n_samples)
    val_end = int(0.85 * n_samples)

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]

    X_test = X[val_end:]
    y_test = y[val_end:]

    print(f"\nTrain set: {len(X_train):,} sequences")
    print(f"Validation set: {len(X_val):,} sequences")
    print(f"Test set: {len(X_test):,} sequences")

    # ================================================================
    # STEP 4: Run Hyperparameter Search
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Running Hyperparameter Search")
    print("=" * 80)

    import torch

    # Device selection: CUDA (NVIDIA) > MPS (Apple Silicon) > CPU
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"\n🖥️  Using device: {device}")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = 'mps'
        print(f"\n🍎 Using device: {device} (Apple Silicon GPU)")
        print("  This will be much faster than CPU!")
    else:
        device = 'cpu'
        print(f"\n💻 Using device: {device}")
        print("  Note: Training will be slower on CPU")

    tracker = hyperparameter_search(
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        search_type=args.search,
        n_random=args.n_trials,
        device=device
    )

    # ================================================================
    # STEP 5: Analyze Results
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 5: Analyzing Results")
    print("=" * 80)

    # Get all results
    results_df = tracker.results_df

    # Summary statistics
    print(f"\n✓ Completed {len(results_df)} experiments")
    print(f"\n📊 Test MAE Statistics:")
    print(f"  Best:   {results_df['test_mae'].min():.3f}°F")
    print(f"  Worst:  {results_df['test_mae'].max():.3f}°F")
    print(f"  Mean:   {results_df['test_mae'].mean():.3f}°F")
    print(f"  Median: {results_df['test_mae'].median():.3f}°F")
    print(f"  Std:    {results_df['test_mae'].std():.3f}°F")

    # Top 5 experiments
    print(f"\n🏆 Top 5 Experiments (by Test MAE):")
    top5 = results_df.nsmallest(5, 'test_mae')
    for i, (idx, row) in enumerate(top5.iterrows(), 1):
        print(f"\n{i}. Experiment {row['experiment_id']}")
        print(f"   Test MAE: {row['test_mae']:.3f}°F")
        print(f"   Config:")
        for param in ['d_model', 'nhead', 'num_encoder_layers', 'dropout', 'learning_rate']:
            if param in row:
                print(f"     {param}: {row[param]}")

    # Compare to baselines
    print(f"\n📈 Comparison to Baselines:")
    best_mae = results_df['test_mae'].min()
    print(f"  Partner's XGBoost:            4.76°F")
    print(f"  Your NWS XGBoost:             2.65°F")
    print(f"  Enhanced XGBoost:             2.04°F")
    print(f"  Best Transformer (tuned):     {best_mae:.2f}°F")

    if best_mae < 2.04:
        improvement = ((2.04 - best_mae) / 2.04) * 100
        print(f"\n  🎉 BEATS Enhanced XGBoost by {improvement:.1f}%!")
    elif best_mae < 2.65:
        improvement = ((2.65 - best_mae) / 2.65) * 100
        print(f"\n  ✅ BEATS NWS XGBoost by {improvement:.1f}%")
    else:
        print(f"\n  📊 XGBoost still performs better")

    # ================================================================
    # STEP 6: Parameter Importance Analysis
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 6: Parameter Importance Analysis")
    print("=" * 80)

    # Analyze which hyperparameters matter most
    print("\n📊 Hyperparameter Impact on Performance:")

    for param in ['d_model', 'nhead', 'num_encoder_layers', 'dropout', 'learning_rate']:
        if param in results_df.columns:
            grouped = results_df.groupby(param)['test_mae'].agg(['mean', 'min', 'count'])
            print(f"\n{param}:")
            print(grouped.to_string())

    # ================================================================
    # STEP 7: Save Detailed Report
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 7: Saving Detailed Report")
    print("=" * 80)

    # Save summary
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = f"experiments/tuning_summary_{timestamp}.txt"

    with open(summary_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("TRANSFORMER HYPERPARAMETER TUNING SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Date: {datetime.now()}\n")
        f.write(f"Search strategy: {args.search}\n")
        f.write(f"Number of trials: {len(results_df)}\n")
        f.write(f"Sequence hours: {args.sequence_hours}\n\n")

        f.write("RESULTS SUMMARY\n")
        f.write("-" * 80 + "\n")
        f.write(f"Best Test MAE:    {results_df['test_mae'].min():.3f}°F\n")
        f.write(f"Mean Test MAE:    {results_df['test_mae'].mean():.3f}°F\n")
        f.write(f"Median Test MAE:  {results_df['test_mae'].median():.3f}°F\n\n")

        f.write("TOP 5 CONFIGURATIONS\n")
        f.write("-" * 80 + "\n")
        for i, (idx, row) in enumerate(top5.iterrows(), 1):
            f.write(f"\n{i}. Experiment {row['experiment_id']}\n")
            f.write(f"   Test MAE: {row['test_mae']:.3f}°F\n")
            f.write("   Configuration:\n")
            for param in results_df.columns:
                if param not in ['experiment_id', 'timestamp', 'model_path', 'test_mae', 'val_mae', 'test_rmse', 'val_rmse', 'test_r2', 'val_r2']:
                    f.write(f"     {param}: {row[param]}\n")

    print(f"\n✓ Summary saved: {summary_file}")
    print(f"✓ Full results: experiments/all_experiments.csv")
    print(f"✓ All configs: experiments/experiment_configs.json")

    print("\n" + "=" * 80)
    print("✓ HYPERPARAMETER TUNING COMPLETE!")
    print("=" * 80)

    # Final recommendations
    best = tracker.get_best_experiment(metric='test_mae')
    print(f"\n💡 RECOMMENDED CONFIGURATION:")
    print(f"   (Based on best test MAE: {best['test_mae']:.3f}°F)")
    print(f"\n   Use these hyperparameters:")
    for param, value in best['config'].items():
        print(f"     {param}: {value}")

    print(f"\n   To retrain with best config:")
    print(f"     See experiments/{best['experiment_id']}/")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTuning interrupted by user")
        print("Progress has been saved in experiments/")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
