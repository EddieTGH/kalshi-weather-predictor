# ython train_5min_model.py

# TRAINING 5-MINUTE OBSERVATION MODEL

[1/6] Loading training data...
✓ Loaded 331 days
Date range: 2025-01-20 to 2025-12-28

[2/6] Preparing features and target...
Total features: 44
Target: confirmed_high

[3/6] Splitting train/test sets (80/20 chronological)...
Training set: 264 days
Test set: 67 days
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
MAE: 0.060°F
RMSE: 0.079°F

Test Performance:
MAE: 1.230°F
RMSE: 1.567°F

[6/6] Saving model and outputs...
✓ Model saved to: outputs_9hr/model.pkl
✓ Feature importance saved to: outputs_9hr/feature_importance.csv

Top 10 Most Important Features: 36. forecast_ensemble_high_mean 0.2972 33. forecast_gfs_hrrr_high 0.2878 35. forecast_gfs_seamless_high 0.1896 29. lag_5 0.0393 32. lag_50 0.0357 27. lag_1 0.0349 30. lag_10 0.0342 31. lag_20 0.0305 28. lag_3 0.0253 34. forecast_ncep_nbm_conus_high 0.0149
✓ Test predictions saved to: outputs_9hr/test_predictions.csv

Test Set Error Distribution:
Mean error: 0.69°F
Median abs error: 1.04°F
95th percentile abs error: 2.79°F
Max abs error: 4.60°F

Worst 5 Predictions:
date actual_high predicted_high error
2025-11-25 47.0 42.399471 -4.600529
2025-12-05 37.0 40.959892 3.959892
2025-12-18 45.0 48.119926 3.119926
2025-12-09 61.0 63.822727 2.822727
2025-11-24 55.0 57.714355 2.714355

================================================================================
✓ TRAINING COMPLETE
================================================================================

Model Performance Summary:
Test MAE: 1.230°F
Test RMSE: 1.567°F

Outputs:

- outputs_9hr/model.pkl
- outputs_9hr/feature_importance.csv
- outputs_9hr/test_predictions.csv

Next step: Run predict_with_5min_model.py for real-time predictions
