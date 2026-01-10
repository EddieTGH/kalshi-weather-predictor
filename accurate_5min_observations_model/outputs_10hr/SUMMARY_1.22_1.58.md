# python train_5min_model.py

# TRAINING 5-MINUTE OBSERVATION MODEL

[1/6] Loading training data...
✓ Loaded 330 days
Date range: 2025-01-20 to 2025-12-28

[2/6] Preparing features and target...
Total features: 49
Target: confirmed_high

[3/6] Splitting train/test sets (80/20 chronological)...
Training set: 264 days
Test set: 66 days
Test date range: 2025-10-24 to 2025-12-28

[4/6] Training XGBoost model...
Hyperparameters:
n_estimators: 200
max_depth: 6
learning_rate: 0.05
subsample: 0.8
colsample_bytree: 0.8
random_state: 42
✓ Training complete

[5/6] Evaluating on test set...

Training Performance:
MAE: 0.059°F
RMSE: 0.077°F

Test Performance:
MAE: 1.223°F
RMSE: 1.582°F

[6/6] Saving model and outputs...
✓ Model saved to: outputs_10hr/model.pkl
✓ Feature importance saved to: outputs_10hr/feature_importance.csv

Top 10 Most Important Features: 35. lag_10 0.3008 38. forecast_gfs_hrrr_high 0.2044 33. lag_3 0.1740 41. forecast_ensemble_high_mean 0.0926 40. forecast_gfs_seamless_high 0.0721 39. forecast_ncep_nbm_conus_high 0.0534 32. lag_1 0.0365 37. lag_50 0.0232 34. lag_5 0.0143 36. lag_20 0.0127
✓ Test predictions saved to: outputs_10hr/test_predictions.csv

Test Set Error Distribution:
Mean error: 0.46°F
Median abs error: 0.90°F
95th percentile abs error: 3.01°F
Max abs error: 4.82°F

Worst 5 Predictions:
date actual_high predicted_high error
2025-11-25 47.0 42.178135 -4.821865
2025-11-29 36.0 32.371685 -3.628315
2025-12-18 45.0 48.061600 3.061600
2025-12-05 37.0 40.057846 3.057846
2025-12-07 46.0 48.864609 2.864609

================================================================================
✓ TRAINING COMPLETE
================================================================================

Model Performance Summary:
Test MAE: 1.223°F
Test RMSE: 1.582°F

Outputs:

- outputs_10hr/model.pkl
- outputs_10hr/feature_importance.csv
- outputs_10hr/test_predictions.csv

Next step: Run predict_with_5min_model.py for real-time predictions
