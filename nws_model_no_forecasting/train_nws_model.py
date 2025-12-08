"""
Train NWS Time Series Model

Trains an XGBoost model to predict KDEN daily high temperatures
using features extracted from morning observations (up to noon).

This model does NOT use weather variables such as (dwpf min/max/mean, sknt mean/max, relh_mean, p0li_sum)
This model does NOT use forecast data
This model only uses NWS historical observation data.

Usage:
    python train_nws_model.py

Output:
    outputs/nws_model.pkl - Trained model
    outputs/nws_model_metrics.csv - Performance metrics
    outputs/nws_model_predictions.csv - Test set predictions
"""
import pandas as pd
import numpy as np
import os
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from models.xgboost_model import XGBoostModel


def train_nws_model():
    """Train and evaluate NWS time series model."""

    print("=" * 80)
    print("NWS TIME SERIES MODEL TRAINING")
    print("=" * 80)

    # Create output directory
    os.makedirs('outputs', exist_ok=True)

    # ================================================================
    # STEP 1: Load Training Data
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 1: Loading Training Data")
    print("=" * 80)

    data_file = 'data/nws_training_data.csv'
    if not os.path.exists(data_file):
        print(f"\n✗ Error: Training data not found: {data_file}")
        print("Please run: python collect_and_prepare_nws_data.py")
        return

    print(f"\nLoading: {data_file}")
    df = pd.read_csv(data_file)
    print(f"  Loaded {len(df):,} days")
    print(f"  Columns: {len(df.columns)}")

    # ================================================================
    # STEP 2: Define Features and Target
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 2: Defining Features and Target")
    print("=" * 80)

    # Features from morning observations
    feature_cols = [
        'temp_max_so_far',      # Highest temp observed before noon
        'temp_min_morning',     # Lowest temp in morning
        'temp_mean_morning',    # Average morning temp
        'temp_std_morning',     # Variability in morning temps
        'temp_trend',           # Rate of temperature increase (°F/hour)
        'num_obs_morning',      # Number of observations

        # Temporal features
        'day_of_year_sin',      # Seasonal patterns
        'day_of_year_cos',
        'month_sin',
        'month_cos',

        # Lagged features (recent history)
        'tmax_lag_1d',          # Yesterday's high
        'tmax_lag_2d',          # 2 days ago
        'tmax_lag_3d',          # 3 days ago
    ]

    # Check which features are available
    available_features = [col for col in feature_cols if col in df.columns]
    missing_features = [col for col in feature_cols if col not in df.columns]

    print(f"\nFeatures available: {len(available_features)}/{len(feature_cols)}")
    if missing_features:
        print(f"  Missing features: {missing_features}")
        print("  (These will be excluded)")

    feature_cols = available_features

    # Target variable
    target_col = 'TMAX'

    print(f"\nTarget variable: {target_col}")
    print(f"Features being used ({len(feature_cols)}):")
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i:2d}. {col}")

    # ================================================================
    # STEP 3: Prepare Data
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 3: Preparing Data")
    print("=" * 80)

    X = df[feature_cols].copy()
    y = df[target_col].copy()
    dates = df['date'].copy()

    print(f"\nInitial data shape: {X.shape}")

    # Check for missing values
    missing_X = X.isna().sum()
    missing_y = y.isna().sum()

    print(f"\nMissing values in target (TMAX): {missing_y}")
    if missing_X.sum() > 0:
        print("\nMissing values in features:")
        for col in missing_X[missing_X > 0].index:
            print(f"  {col}: {missing_X[col]} ({100*missing_X[col]/len(X):.1f}%)")

    # Remove rows with missing values
    valid_mask = ~(X.isna().any(axis=1) | y.isna())
    X = X[valid_mask]
    y = y[valid_mask]
    dates = dates[valid_mask]

    print(f"\nAfter removing missing values: {X.shape}")
    print(f"  Removed {(~valid_mask).sum()} rows")

    # ================================================================
    # STEP 4: Time-Based Train/Test Split
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Creating Train/Test Split")
    print("=" * 80)

    # Use 80/20 time-based split (NOT random!)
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
    print("STEP 5: Training XGBoost Model")
    print("=" * 80)

    print("\nInitializing XGBoost model...")
    model = XGBoostModel()

    print("Training...")
    model.train(X_train, y_train)
    print("✓ Training complete!")

    # ================================================================
    # STEP 6: Evaluate on Test Set
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 6: Evaluating Model Performance")
    print("=" * 80)

    # Make predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Calculate metrics
    def calculate_metrics(y_true, y_pred, set_name):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)

        # Additional metrics
        errors = y_pred - y_true
        mean_error = np.mean(errors)
        underestimate = (errors < 0).sum()
        overestimate = (errors > 0).sum()

        print(f"\n{set_name} Set Performance:")
        print(f"  MAE:  {mae:.2f}°F")
        print(f"  RMSE: {rmse:.2f}°F")
        print(f"  R²:   {r2:.4f}")
        print(f"  Mean Error: {mean_error:+.2f}°F")
        print(f"  Underestimates: {underestimate} ({100*underestimate/len(y_true):.1f}%)")
        print(f"  Overestimates:  {overestimate} ({100*overestimate/len(y_true):.1f}%)")

        return {
            'Set': set_name,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'Mean_Error': mean_error,
            'Underestimates': underestimate,
            'Overestimates': overestimate,
            'N': len(y_true)
        }

    train_metrics = calculate_metrics(y_train, y_pred_train, "Train")
    test_metrics = calculate_metrics(y_test, y_pred_test, "Test")

    # ================================================================
    # STEP 7: Feature Importance
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 7: Feature Importance")
    print("=" * 80)

    importance_df = model.get_feature_importance(top_n=len(feature_cols))
    print("\nTop Features:")
    print(importance_df.to_string(index=False))

    # ================================================================
    # STEP 8: Save Results
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 8: Saving Results")
    print("=" * 80)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save model
    model_file = f'outputs/nws_model_{timestamp}.pkl'
    model.save_model(model_file)
    print(f"\n✓ Model saved: {model_file}")

    # Save metrics
    metrics_df = pd.DataFrame([train_metrics, test_metrics])
    metrics_file = f'outputs/nws_model_metrics_{timestamp}.csv'
    metrics_df.to_csv(metrics_file, index=False)
    print(f"✓ Metrics saved: {metrics_file}")

    # Save feature importance
    importance_file = f'outputs/nws_model_importance_{timestamp}.csv'
    importance_df.to_csv(importance_file, index=False)
    print(f"✓ Feature importance saved: {importance_file}")

    # Save test predictions
    predictions_df = pd.DataFrame({
        'date': dates_test.values,
        'actual_high': y_test.values,
        'predicted_high': y_pred_test,
        'error': y_pred_test - y_test.values,
        'abs_error': np.abs(y_pred_test - y_test.values)
    })
    predictions_file = f'outputs/nws_model_predictions_{timestamp}.csv'
    predictions_df.to_csv(predictions_file, index=False)
    print(f"✓ Test predictions saved: {predictions_file}")

    # ================================================================
    # STEP 9: Summary
    # ================================================================
    print("\n" + "=" * 80)
    print("✓ TRAINING COMPLETE!")
    print("=" * 80)

    print(f"\n📊 Test Set Performance:")
    print(f"   MAE:  {test_metrics['MAE']:.2f}°F")
    print(f"   RMSE: {test_metrics['RMSE']:.2f}°F")
    print(f"   R²:   {test_metrics['R2']:.4f}")

    print(f"\n🏆 Top 3 Most Important Features:")
    for i, row in importance_df.head(3).iterrows():
        print(f"   {i+1}. {row['feature']}: {row['importance']:.1f}")

    print("\n" + "=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("\n1. Compare with your partner's model:")
    print(f"   Partner's MAE: 4.76°F")
    print(f"   Your NWS MAE:  {test_metrics['MAE']:.2f}°F")
    print(f"   Improvement:   {((4.76 - test_metrics['MAE']) / 4.76 * 100):+.1f}%")

    print("\n2. Use for predictions:")
    print(f"   model = XGBoostModel()")
    print(f"   model.load_model('{model_file}')")
    print(f"   predictions = model.predict(your_features)")

    print("\n3. Analyze predictions:")
    print(f"   predictions_df = pd.read_csv('{predictions_file}')")
    print(f"   # See where model performs well vs poorly")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    try:
        train_nws_model()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
