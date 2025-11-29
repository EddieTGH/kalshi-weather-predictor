"""
Demo Ensemble System with Synthetic Data

Demonstrates the full ensemble pipeline with predictive distributions,
probability predictions, and calibration using synthetic predictions.
"""

import pandas as pd
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ensemble import WeightedEnsemble, StackingEnsemble
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge


def generate_synthetic_predictions(n_samples=1000, seed=42):
    """
    Generate synthetic base model predictions.

    Simulates 3 base models with different accuracy levels:
    - Model 1 (Best): MAE ~2.0°F
    - Model 2 (Good): MAE ~2.5°F
    - Model 3 (Baseline): MAE ~3.5°F

    Returns:
        train/val/test predictions and actuals
    """
    np.random.seed(seed)

    # Generate actual temperatures (realistic for Denver)
    # Mean: 60°F, Std: 20°F (varies by season)
    actuals = np.random.normal(60, 20, n_samples)
    actuals = np.clip(actuals, 0, 110)  # Realistic range

    # Model 1: Best model (Enhanced XGBoost)
    # Small bias, low noise
    model1_preds = actuals + np.random.normal(0.5, 2.0, n_samples)

    # Model 2: Good model (Transformer)
    # Small negative bias, moderate noise
    model2_preds = actuals + np.random.normal(-0.3, 2.5, n_samples)

    # Model 3: Baseline model (NWS XGBoost)
    # Larger noise
    model3_preds = actuals + np.random.normal(0.0, 3.5, n_samples)

    # Create DataFrame
    df = pd.DataFrame({
        'model1_enhanced_xgb': model1_preds,
        'model2_transformer': model2_preds,
        'model3_nws_xgb': model3_preds,
        'actual': actuals
    })

    # Split into train/val/test (70/15/15)
    n = len(df)
    train_end = int(n * 0.7)
    val_end = train_end + int(n * 0.15)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df


def evaluate_base_models(train_df, val_df, test_df, model_names):
    """Evaluate individual base model performance."""
    print("\n" + "="*80)
    print("BASE MODEL PERFORMANCE")
    print("="*80)

    for split_name, df in [('TRAIN', train_df), ('VAL', val_df), ('TEST', test_df)]:
        print(f"\n{split_name} SET:")
        print("-" * 40)

        for model_name in model_names:
            mae = np.mean(np.abs(df[model_name] - df['actual']))
            rmse = np.sqrt(np.mean((df[model_name] - df['actual']) ** 2))
            print(f"  {model_name:25s}: MAE = {mae:.2f}°F, RMSE = {rmse:.2f}°F")


def test_weighted_ensemble(train_df, val_df, test_df, model_names):
    """Test weighted ensemble with predictive distributions."""
    print("\n" + "="*80)
    print("WEIGHTED ENSEMBLE WITH PREDICTIVE DISTRIBUTIONS")
    print("="*80)

    for weight_method in ['optimize', 'inverse_mae', 'equal']:
        print(f"\n{weight_method.upper()} WEIGHTS")
        print("-" * 40)

        # Create ensemble
        ensemble = WeightedEnsemble(
            model_names=model_names,
            weight_method=weight_method,
            min_std=0.5
        )

        # Fit on validation set
        val_preds = val_df[model_names]
        val_actuals = val_df['actual']
        ensemble.fit(val_preds, val_actuals)

        # Show learned weights
        weights = ensemble.get_weights()
        print("Learned weights:")
        for name, weight in weights.items():
            print(f"  {name:25s}: {weight:.3f}")

        # Show model uncertainties
        print("\nModel uncertainties (σ):")
        for name, std in ensemble.metadata['model_stds'].items():
            print(f"  {name:25s}: {std:.2f}°F")

        # Evaluate on test set
        test_preds = test_df[model_names]
        test_actuals = test_df['actual']

        metrics = ensemble.evaluate(test_preds, test_actuals)
        print(f"\nTEST PERFORMANCE:")
        print(f"  MAE:  {metrics['mae']:.2f}°F")
        print(f"  RMSE: {metrics['rmse']:.2f}°F")

        # Test predictive distribution
        print("\nPREDICTIVE DISTRIBUTION (first 3 test samples):")
        mu, sigma = ensemble.predict_dist(test_preds.head(3))
        for i in range(3):
            actual = test_actuals.iloc[i]
            print(f"  Sample {i+1}: Predicted {mu[i]:.1f} ± {sigma[i]:.1f}°F, Actual {actual:.1f}°F, Error {abs(mu[i]-actual):.1f}°F")

        if weight_method == 'optimize':
            # Save best ensemble for probability testing
            best_ensemble = ensemble

    return best_ensemble


def test_stacking_ensemble(train_df, val_df, test_df, model_names):
    """Test stacking ensemble."""
    print("\n" + "="*80)
    print("STACKING ENSEMBLE")
    print("="*80)

    for learner_name, meta_learner in [('Ridge', Ridge(alpha=1.0)),
                                        ('GBM', GradientBoostingRegressor(n_estimators=100, random_state=42))]:
        print(f"\n{learner_name.upper()} META-LEARNER")
        print("-" * 40)

        # Create ensemble
        ensemble = StackingEnsemble(
            model_names=model_names,
            meta_learner=meta_learner,
            use_original_features=False,
            min_std=0.5
        )

        # Fit on validation set
        val_preds = val_df[model_names]
        val_actuals = val_df['actual']
        ensemble.fit(val_preds, val_actuals)

        print(f"Meta-learner: {ensemble.metadata['meta_learner']}")
        print(f"Residual std: {ensemble.metadata['residual_std']:.2f}°F")

        # Show feature importance
        importance = ensemble.get_feature_importance()
        if importance:
            print("\nFeature importance:")
            for name, imp in importance.items():
                print(f"  {name:25s}: {imp:.3f}")

        # Evaluate on test set
        test_preds = test_df[model_names]
        test_actuals = test_df['actual']

        metrics = ensemble.evaluate(test_preds, test_actuals)
        print(f"\nTEST PERFORMANCE:")
        print(f"  MAE:  {metrics['mae']:.2f}°F")
        print(f"  RMSE: {metrics['rmse']:.2f}°F")


def test_probability_predictions(ensemble, test_df, model_names):
    """Test probability predictions for Kalshi markets."""
    print("\n" + "="*80)
    print("PROBABILITY PREDICTIONS FOR KALSHI MARKETS")
    print("="*80)

    test_preds = test_df[model_names]
    test_actuals = test_df['actual']

    # Test on first sample
    sample_preds = test_preds.head(1)
    sample_actual = test_actuals.iloc[0]

    mu, sigma = ensemble.predict_dist(sample_preds)

    print(f"\nTest Sample 1:")
    print(f"  Predicted: {mu[0]:.1f} ± {sigma[0]:.1f}°F")
    print(f"  Actual:    {sample_actual:.1f}°F")
    print()

    # Test different thresholds (typical Kalshi markets)
    thresholds = [50, 60, 70, 80, 90]

    print("Market probabilities P(T_max >= threshold):")
    print("-" * 60)
    for threshold in thresholds:
        prob = ensemble.predict_probability(sample_preds, threshold)[0]
        actual_event = sample_actual >= threshold

        print(f"  T >= {threshold}°F: {prob:6.1%}  [Actual: {str(actual_event):5s}]")


def test_calibration(ensemble, val_df, test_df, model_names):
    """Test probability calibration."""
    print("\n" + "="*80)
    print("PROBABILITY CALIBRATION")
    print("="*80)

    val_preds = val_df[model_names]
    val_actuals = val_df['actual']

    # Fit calibration
    thresholds = list(range(40, 90, 5))
    print(f"\nFitting isotonic calibration on {len(thresholds)} thresholds...")

    ensemble.fit_calibration(
        val_preds,
        val_actuals,
        thresholds=thresholds,
        method='isotonic'
    )

    print(f"✓ Calibration fitted")
    print(f"  Method: {ensemble.metadata['calibration_method']}")
    print(f"  Samples: {ensemble.metadata['calibration_n_samples']}")

    # Compare raw vs calibrated on test set
    test_preds = test_df[model_names]
    test_actuals = test_df['actual']

    print("\nRaw vs Calibrated probabilities (first test sample):")
    print("-" * 60)

    sample_preds = test_preds.head(1)
    sample_actual = test_actuals.iloc[0]

    mu, sigma = ensemble.predict_dist(sample_preds)
    print(f"Predicted: {mu[0]:.1f} ± {sigma[0]:.1f}°F, Actual: {sample_actual:.1f}°F")
    print()

    for threshold in [60, 70, 80]:
        prob_raw = ensemble.predict_probability(sample_preds, threshold)[0]
        prob_cal = ensemble.predict_probability_calibrated(sample_preds, threshold)[0]
        actual_event = sample_actual >= threshold

        print(f"  T >= {threshold}°F: Raw={prob_raw:6.1%}, Calibrated={prob_cal:6.1%}  [Actual: {actual_event}]")

    # Evaluate calibration quality on full test set
    print("\nCalibration quality on full test set:")
    print("-" * 60)

    from sklearn.metrics import brier_score_loss

    # Test on threshold = 70°F
    threshold = 70
    probs_raw = ensemble.predict_probability(test_preds, threshold)
    probs_cal = ensemble.predict_probability_calibrated(test_preds, threshold)
    actual_events = (test_actuals >= threshold).astype(int)

    brier_raw = brier_score_loss(actual_events, probs_raw)
    brier_cal = brier_score_loss(actual_events, probs_cal)

    print(f"  Threshold: {threshold}°F")
    print(f"  Brier score (raw):        {brier_raw:.4f}")
    print(f"  Brier score (calibrated): {brier_cal:.4f}")
    print(f"  Improvement: {((brier_raw - brier_cal) / brier_raw * 100):+.1f}%")


def main():
    """Run full ensemble demo."""
    print("\n" + "="*80)
    print("ENSEMBLE SYSTEM DEMO WITH PREDICTIVE DISTRIBUTIONS")
    print("="*80)
    print("\nThis demo uses synthetic predictions to demonstrate:")
    print("  ✓ Weighted ensembles with law of total variance")
    print("  ✓ Stacking ensembles with meta-learners")
    print("  ✓ Predictive distributions (μ, σ)")
    print("  ✓ Probability predictions P(T >= threshold)")
    print("  ✓ Isotonic calibration")
    print()

    # Generate synthetic data
    print("\n" + "="*80)
    print("GENERATING SYNTHETIC DATA")
    print("="*80)

    train_df, val_df, test_df = generate_synthetic_predictions(n_samples=1000)

    model_names = ['model1_enhanced_xgb', 'model2_transformer', 'model3_nws_xgb']

    print(f"✓ Generated synthetic predictions from 3 base models")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Val:   {len(val_df)} samples")
    print(f"  Test:  {len(test_df)} samples")

    # Evaluate base models
    evaluate_base_models(train_df, val_df, test_df, model_names)

    # Test weighted ensemble
    best_ensemble = test_weighted_ensemble(train_df, val_df, test_df, model_names)

    # Test stacking ensemble
    test_stacking_ensemble(train_df, val_df, test_df, model_names)

    # Test probability predictions
    test_probability_predictions(best_ensemble, test_df, model_names)

    # Test calibration
    test_calibration(best_ensemble, val_df, test_df, model_names)

    print("\n" + "="*80)
    print("✓ DEMO COMPLETE!")
    print("="*80)
    print("\nAll ensemble features validated:")
    print("  ✓ Weighted ensemble with optimized weights")
    print("  ✓ Law of total variance for uncertainty")
    print("  ✓ Predictive distributions (μ, σ)")
    print("  ✓ Probability predictions for Kalshi markets")
    print("  ✓ Isotonic calibration")
    print("\nReady to use with real model predictions!")


if __name__ == '__main__':
    main()
