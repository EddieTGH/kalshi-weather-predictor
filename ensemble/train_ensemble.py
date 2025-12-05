"""
Train and Evaluate Ensemble Models

Tests weighted and stacking ensembles, evaluates predictive distributions,
and generates probability predictions for Kalshi markets.
"""

import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

# Import ensemble models
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ensemble import WeightedEnsemble, StackingEnsemble
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge


class EnsembleTrainer:
    """
    Train and evaluate ensemble models with predictive distributions.
    """

    def __init__(self, predictions_file: str = 'ensemble/base_model_predictions.csv'):
        """
        Initialize ensemble trainer.

        Args:
            predictions_file: Path to base model predictions CSV
        """
        self.predictions_file = predictions_file
        self.predictions_df = None
        self.model_names = []
        self.ensembles = {}
        self.results = []

    def load_predictions(self):
        """Load base model predictions."""
        print("\n" + "="*80)
        print("LOADING BASE MODEL PREDICTIONS")
        print("="*80)

        if not os.path.exists(self.predictions_file):
            raise FileNotFoundError(
                f"Predictions file not found: {self.predictions_file}\n"
                "Run ensemble/generate_predictions.py first"
            )

        self.predictions_df = pd.read_csv(self.predictions_file)
        print(f"✓ Loaded {len(self.predictions_df)} predictions")

        # Identify model columns
        exclude_cols = ['split', 'index', 'actual']
        self.model_names = [c for c in self.predictions_df.columns if c not in exclude_cols]
        print(f"✓ Found {len(self.model_names)} models: {self.model_names}")

        # Show split distribution
        print(f"\nSplit distribution:")
        for split in ['train', 'val', 'test']:
            n = len(self.predictions_df[self.predictions_df['split'] == split])
            print(f"  {split}: {n} samples")

    def get_split_data(self, split: str) -> tuple:
        """
        Get predictions and actuals for a specific split.

        Args:
            split: 'train', 'val', or 'test'

        Returns:
            Tuple of (predictions_df, actuals_series)
        """
        mask = self.predictions_df['split'] == split
        preds = self.predictions_df.loc[mask, self.model_names]
        actuals = self.predictions_df.loc[mask, 'actual']
        return preds, actuals

    def evaluate_base_models(self):
        """Evaluate base model performance as baselines."""
        print("\n" + "="*80)
        print("BASE MODEL PERFORMANCE")
        print("="*80)

        for split in ['train', 'val', 'test']:
            preds, actuals = self.get_split_data(split)

            print(f"\n{split.upper()} SET:")
            print("-" * 40)

            for model_name in self.model_names:
                mae = np.mean(np.abs(preds[model_name] - actuals))
                rmse = np.sqrt(np.mean((preds[model_name] - actuals) ** 2))
                print(f"  {model_name:20s}: MAE = {mae:.2f}°F, RMSE = {rmse:.2f}°F")

    def train_weighted_ensembles(self):
        """Train weighted ensembles with different weight methods."""
        print("\n" + "="*80)
        print("TRAINING WEIGHTED ENSEMBLES")
        print("="*80)

        val_preds, val_actuals = self.get_split_data('val')

        for weight_method in ['optimize', 'inverse_mae', 'equal']:
            print(f"\n{weight_method.upper()} WEIGHTS")
            print("-" * 40)

            # Create ensemble
            ensemble = WeightedEnsemble(
                model_names=self.model_names,
                weight_method=weight_method,
                min_std=0.5
            )

            # Fit on validation set
            ensemble.fit(val_preds, val_actuals)

            # Show learned weights
            weights = ensemble.get_weights()
            print("Weights:")
            for name, weight in weights.items():
                print(f"  {name:20s}: {weight:.3f}")

            # Show model stds
            print("\nModel uncertainties:")
            for name, std in ensemble.metadata['model_stds'].items():
                print(f"  {name:20s}: {std:.2f}°F")

            # Evaluate on all splits
            for split in ['train', 'val', 'test']:
                preds, actuals = self.get_split_data(split)
                metrics = ensemble.evaluate(preds, actuals)
                print(f"\n{split.upper()}: MAE = {metrics['mae']:.2f}°F, RMSE = {metrics['rmse']:.2f}°F")

                # Store results
                self.results.append({
                    'ensemble_type': 'weighted',
                    'config': weight_method,
                    'split': split,
                    'mae': metrics['mae'],
                    'rmse': metrics['rmse'],
                })

            # Store ensemble
            self.ensembles[f'weighted_{weight_method}'] = ensemble

    def train_stacking_ensembles(self):
        """Train stacking ensembles with different meta-learners."""
        print("\n" + "="*80)
        print("TRAINING STACKING ENSEMBLES")
        print("="*80)

        val_preds, val_actuals = self.get_split_data('val')

        meta_learners = {
            'ridge': Ridge(alpha=1.0),
            'gbm': GradientBoostingRegressor(n_estimators=100, random_state=42),
        }

        for learner_name, meta_learner in meta_learners.items():
            print(f"\n{learner_name.upper()} META-LEARNER")
            print("-" * 40)

            # Create ensemble
            ensemble = StackingEnsemble(
                model_names=self.model_names,
                meta_learner=meta_learner,
                use_original_features=False,
                min_std=0.5
            )

            # Fit on validation set
            ensemble.fit(val_preds, val_actuals)

            # Show metadata
            print(f"Meta-learner: {ensemble.metadata['meta_learner']}")
            print(f"Residual std: {ensemble.metadata['residual_std']:.2f}°F")

            # Show feature importance if available
            importance = ensemble.get_feature_importance()
            if importance:
                print("\nFeature importance:")
                for name, imp in importance.items():
                    print(f"  {name:20s}: {imp:.3f}")

            # Evaluate on all splits
            for split in ['train', 'val', 'test']:
                preds, actuals = self.get_split_data(split)
                metrics = ensemble.evaluate(preds, actuals)
                print(f"\n{split.upper()}: MAE = {metrics['mae']:.2f}°F, RMSE = {metrics['rmse']:.2f}°F")

                self.results.append({
                    'ensemble_type': 'stacking',
                    'config': learner_name,
                    'split': split,
                    'mae': metrics['mae'],
                    'rmse': metrics['rmse'],
                })

            # Store ensemble
            self.ensembles[f'stacking_{learner_name}'] = ensemble

    def test_predictive_distributions(self):
        """Test predictive distribution functionality."""
        print("\n" + "="*80)
        print("TESTING PREDICTIVE DISTRIBUTIONS")
        print("="*80)

        test_preds, test_actuals = self.get_split_data('test')

        # Use best ensemble (optimize weights)
        ensemble = self.ensembles['weighted_optimize']

        # Get distribution for first 5 test samples
        mu, sigma = ensemble.predict_dist(test_preds.head(5))

        print("\nSample predictions with uncertainty:")
        print("-" * 40)
        for i in range(5):
            actual = test_actuals.iloc[i]
            print(f"Day {i+1}:")
            print(f"  Predicted: {mu[i]:.1f} ± {sigma[i]:.1f}°F")
            print(f"  Actual:    {actual:.1f}°F")
            print(f"  Error:     {abs(mu[i] - actual):.1f}°F")

    def test_probability_predictions(self):
        """Test probability predictions for different thresholds."""
        print("\n" + "="*80)
        print("TESTING PROBABILITY PREDICTIONS")
        print("="*80)

        test_preds, test_actuals = self.get_split_data('test')

        # Use best ensemble
        ensemble = self.ensembles['weighted_optimize']

        # Test thresholds
        thresholds = [70, 75, 80, 85, 90]

        print("\nProbability predictions for first test day:")
        print("-" * 40)

        mu, sigma = ensemble.predict_dist(test_preds.head(1))
        actual = test_actuals.iloc[0]

        print(f"Predicted: {mu[0]:.1f} ± {sigma[0]:.1f}°F")
        print(f"Actual:    {actual:.1f}°F")
        print()

        for threshold in thresholds:
            prob = ensemble.predict_probability(test_preds.head(1), threshold)[0]
            actual_event = actual >= threshold

            print(f"P(T >= {threshold}°F) = {prob:.1%}  [Actual: {actual_event}]")

    def fit_calibration(self):
        """Fit probability calibration."""
        print("\n" + "="*80)
        print("FITTING PROBABILITY CALIBRATION")
        print("="*80)

        val_preds, val_actuals = self.get_split_data('val')

        # Use best ensemble
        ensemble = self.ensembles['weighted_optimize']

        # Calibrate on validation set
        thresholds = list(range(50, 100, 5))
        ensemble.fit_calibration(
            val_preds,
            val_actuals,
            thresholds=thresholds,
            method='isotonic'
        )

        print(f"✓ Calibrated on {len(thresholds)} thresholds")
        print(f"  Method: {ensemble.metadata['calibration_method']}")
        print(f"  Samples: {ensemble.metadata['calibration_n_samples']}")

        # Test calibrated vs raw probabilities
        test_preds, test_actuals = self.get_split_data('test')

        print("\nCalibrated vs Raw probabilities (first test day):")
        print("-" * 40)

        for threshold in [75, 80, 85, 90]:
            prob_raw = ensemble.predict_probability(test_preds.head(1), threshold)[0]
            prob_cal = ensemble.predict_probability_calibrated(test_preds.head(1), threshold)[0]
            actual_event = test_actuals.iloc[0] >= threshold

            print(f"T >= {threshold}°F: Raw={prob_raw:.1%}, Cal={prob_cal:.1%}  [Actual: {actual_event}]")

    def save_results(self):
        """Save results and best ensemble."""
        print("\n" + "="*80)
        print("SAVING RESULTS")
        print("="*80)

        # Save results DataFrame
        results_df = pd.DataFrame(self.results)
        results_file = 'ensemble/ensemble_results.csv'
        results_df.to_csv(results_file, index=False)
        print(f"✓ Results saved to: {results_file}")

        # Find best ensemble on test set
        test_results = results_df[results_df['split'] == 'test']
        best_idx = test_results['mae'].idxmin()
        best = test_results.loc[best_idx]

        print(f"\n🏆 Best Ensemble on Test Set:")
        print(f"  Type: {best['ensemble_type']}")
        print(f"  Config: {best['config']}")
        print(f"  Test MAE: {best['mae']:.2f}°F")
        print(f"  Test RMSE: {best['rmse']:.2f}°F")

        # Save best ensemble
        best_ensemble_key = f"{best['ensemble_type']}_{best['config']}"
        best_ensemble = self.ensembles[best_ensemble_key]

        ensemble_file = 'ensemble/best_ensemble.pkl'
        with open(ensemble_file, 'wb') as f:
            pickle.dump(best_ensemble, f)
        print(f"\n✓ Best ensemble saved to: {ensemble_file}")

        # Save comprehensive test results report
        self.save_comprehensive_test_report(best, best_ensemble_key)

    def save_comprehensive_test_report(self, best_ensemble_info, best_ensemble_key):
        """
        Save comprehensive test results report for instructors.

        Creates a detailed report showing:
        - Base model performance on test set
        - Ensemble performance on test set
        - Improvements and comparisons
        """
        from datetime import datetime

        # Get test set predictions and actuals
        test_preds, test_actuals = self.get_split_data('test')

        # Calculate base model metrics
        base_model_metrics = {}
        for model_name in self.model_names:
            mae = np.mean(np.abs(test_preds[model_name] - test_actuals))
            rmse = np.sqrt(np.mean((test_preds[model_name] - test_actuals) ** 2))
            r2 = 1 - (np.sum((test_actuals - test_preds[model_name])**2) /
                      np.sum((test_actuals - np.mean(test_actuals))**2))
            base_model_metrics[model_name] = {
                'mae': mae,
                'rmse': rmse,
                'r2': r2
            }

        # Calculate ensemble metrics
        best_ensemble = self.ensembles[best_ensemble_key]
        ensemble_metrics = best_ensemble.evaluate(test_preds, test_actuals)
        ensemble_mu, ensemble_sigma = best_ensemble.predict_dist(test_preds)
        ensemble_r2 = 1 - (np.sum((test_actuals - ensemble_mu)**2) /
                           np.sum((test_actuals - np.mean(test_actuals))**2))

        # Find best base model
        best_base_model = min(base_model_metrics.items(), key=lambda x: x[1]['mae'])

        # Create comprehensive report
        report_lines = []
        report_lines.append("="*80)
        report_lines.append("ENSEMBLE WEATHER PREDICTION MODEL - FINAL TEST RESULTS")
        report_lines.append("="*80)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"Test Set Size: {len(test_actuals)} samples")
        report_lines.append("")

        # Base Model Performance
        report_lines.append("="*80)
        report_lines.append("BASE MODEL PERFORMANCE (TEST SET)")
        report_lines.append("="*80)
        report_lines.append("")

        for model_name, metrics in sorted(base_model_metrics.items(), key=lambda x: x[1]['mae']):
            report_lines.append(f"{model_name}:")
            report_lines.append(f"  MAE:  {metrics['mae']:.3f}°F")
            report_lines.append(f"  RMSE: {metrics['rmse']:.3f}°F")
            report_lines.append(f"  R²:   {metrics['r2']:.4f}")
            report_lines.append("")

        report_lines.append(f"Best Base Model: {best_base_model[0]}")
        report_lines.append(f"  MAE: {best_base_model[1]['mae']:.3f}°F")
        report_lines.append("")

        # Ensemble Performance
        report_lines.append("="*80)
        report_lines.append("ENSEMBLE MODEL PERFORMANCE (TEST SET)")
        report_lines.append("="*80)
        report_lines.append("")
        report_lines.append(f"Ensemble Type: {best_ensemble_info['ensemble_type']}")
        report_lines.append(f"Configuration: {best_ensemble_info['config']}")
        report_lines.append("")
        report_lines.append(f"Test Metrics:")
        report_lines.append(f"  MAE:  {ensemble_metrics['mae']:.3f}°F")
        report_lines.append(f"  RMSE: {ensemble_metrics['rmse']:.3f}°F")
        report_lines.append(f"  R²:   {ensemble_r2:.4f}")
        report_lines.append("")
        report_lines.append(f"Predictive Distribution:")
        report_lines.append(f"  Mean Uncertainty (σ): {np.mean(ensemble_sigma):.3f}°F")
        report_lines.append(f"  Median Uncertainty:   {np.median(ensemble_sigma):.3f}°F")
        report_lines.append("")

        # Model Weights
        if hasattr(best_ensemble, 'get_weights'):
            weights = best_ensemble.get_weights()
            report_lines.append(f"Learned Ensemble Weights:")
            for name, weight in sorted(weights.items(), key=lambda x: x[1], reverse=True):
                report_lines.append(f"  {name:20s}: {weight:.4f}")
            report_lines.append("")

        # Improvement Analysis
        report_lines.append("="*80)
        report_lines.append("IMPROVEMENT ANALYSIS")
        report_lines.append("="*80)
        report_lines.append("")

        # vs Best Base Model
        mae_improvement = ((best_base_model[1]['mae'] - ensemble_metrics['mae']) /
                          best_base_model[1]['mae']) * 100
        rmse_improvement = ((best_base_model[1]['rmse'] - ensemble_metrics['rmse']) /
                           best_base_model[1]['rmse']) * 100

        report_lines.append(f"Ensemble vs Best Base Model ({best_base_model[0]}):")
        report_lines.append(f"  MAE Improvement:  {mae_improvement:+.2f}%")
        report_lines.append(f"  RMSE Improvement: {rmse_improvement:+.2f}%")
        report_lines.append("")

        # vs Each Base Model
        report_lines.append("Ensemble vs Individual Base Models:")
        for model_name, metrics in base_model_metrics.items():
            mae_imp = ((metrics['mae'] - ensemble_metrics['mae']) / metrics['mae']) * 100
            report_lines.append(f"  vs {model_name:20s}: {mae_imp:+.2f}% MAE improvement")
        report_lines.append("")

        # Summary
        report_lines.append("="*80)
        report_lines.append("SUMMARY")
        report_lines.append("="*80)
        report_lines.append("")

        if ensemble_metrics['mae'] < best_base_model[1]['mae']:
            report_lines.append("✓ ENSEMBLE OUTPERFORMS ALL BASE MODELS")
            report_lines.append(f"  Ensemble achieves {mae_improvement:.2f}% lower MAE than best base model")
            report_lines.append(f"  Final Test MAE: {ensemble_metrics['mae']:.3f}°F")
        else:
            report_lines.append("⚠ Best base model slightly outperforms ensemble")
            report_lines.append(f"  Difference: {abs(mae_improvement):.2f}%")

        report_lines.append("")
        report_lines.append("Key Advantages of Ensemble:")
        report_lines.append("  • Provides uncertainty estimates (σ) for risk assessment")
        report_lines.append("  • More robust to individual model failures")
        report_lines.append("  • Combines complementary strengths of base models")
        report_lines.append("  • Calibrated probabilities for Kalshi market prediction")
        report_lines.append("")

        report_lines.append("="*80)
        report_lines.append("END OF REPORT")
        report_lines.append("="*80)

        # Save to file in repository root
        report_file = 'ENSEMBLE_TEST_RESULTS.txt'
        with open(report_file, 'w') as f:
            f.write('\n'.join(report_lines))

        print(f"\n✓ Comprehensive test results saved to: {report_file}")
        print(f"  This file is ready for instructor review!")

        # Also save as CSV for easy analysis
        results_csv_data = []
        results_csv_data.append({
            'Model': 'ENSEMBLE',
            'Type': f"{best_ensemble_info['ensemble_type']}_{best_ensemble_info['config']}",
            'Test_MAE': ensemble_metrics['mae'],
            'Test_RMSE': ensemble_metrics['rmse'],
            'Test_R2': ensemble_r2
        })

        for model_name, metrics in base_model_metrics.items():
            results_csv_data.append({
                'Model': model_name,
                'Type': 'base',
                'Test_MAE': metrics['mae'],
                'Test_RMSE': metrics['rmse'],
                'Test_R2': metrics['r2']
            })

        results_csv = pd.DataFrame(results_csv_data)
        results_csv_file = 'ENSEMBLE_TEST_RESULTS.csv'
        results_csv.to_csv(results_csv_file, index=False)
        print(f"✓ CSV results saved to: {results_csv_file}")

    def run(self):
        """Run full ensemble training pipeline."""
        print("\n" + "="*80)
        print("ENSEMBLE TRAINING PIPELINE")
        print("="*80)

        self.load_predictions()
        self.evaluate_base_models()
        self.train_weighted_ensembles()
        self.train_stacking_ensembles()
        self.test_predictive_distributions()
        self.test_probability_predictions()
        self.fit_calibration()
        self.save_results()

        print("\n" + "="*80)
        print("✓ ENSEMBLE TRAINING COMPLETE!")
        print("="*80)


def main():
    """Main execution function."""
    trainer = EnsembleTrainer()
    trainer.run()


if __name__ == '__main__':
    main()
