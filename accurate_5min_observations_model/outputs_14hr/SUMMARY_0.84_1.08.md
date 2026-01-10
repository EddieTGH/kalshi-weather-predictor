# python train_5min_model.py

# TRAINING 5-MINUTE OBSERVATION MODEL

[1/6] Loading training data...
✓ Loaded 328 days
Date range: 2025-01-20 to 2025-12-28

[2/6] Preparing features and target...
Total features: 51
Target: confirmed_high

[3/6] Splitting train/test sets (80/20 chronological)...
Training set: 262 days
Test set: 66 days
Test date range: 2025-10-23 to 2025-12-28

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
MAE: 0.050°F
RMSE: 0.066°F

Test Performance:
MAE: 0.864°F
RMSE: 1.080°F

[6/6] Saving model and outputs...
✓ Model saved to: outputs/model.pkl
✓ Feature importance saved to: outputs/feature_importance.csv

Top 10 Most Important Features: 42. forecast_gfs_seamless_high 0.1956 40. forecast_gfs_hrrr_high 0.1390 35. lag_3 0.1124 38. lag_20 0.0963 43. forecast_ensemble_high_mean 0.0897 39. lag_50 0.0813 37. lag_10 0.0762 36. lag_5 0.0622 9. temp_at_cutoff 0.0403 22. temp_mean_9to12pm 0.0216
✓ Test predictions saved to: outputs/test_predictions.csv

Test Set Error Distribution:
Mean error: 0.33°F
Median abs error: 0.66°F
95th percentile abs error: 2.05°F
Max abs error: 2.67°F

Worst 5 Predictions:
date actual_high predicted_high error
2025-12-18 45.0 47.672333 2.672333
2025-11-05 71.0 73.559486 2.559486
2025-11-25 47.0 44.631855 -2.368145
2025-11-30 25.0 22.889204 -2.110796
2025-10-23 70.0 71.851456 1.851456

================================================================================
✓ TRAINING COMPLETE
================================================================================

Model Performance Summary:
Test MAE: 0.864°F
Test RMSE: 1.080°F

Outputs:

- outputs/model.pkl
- outputs/feature_importance.csv
- outputs/test_predictions.csv

Next step: Run predict_with_5min_model.py for real-time predictions
