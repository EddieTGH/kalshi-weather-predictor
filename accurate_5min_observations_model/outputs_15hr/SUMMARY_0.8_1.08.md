# python train_5min_model.py

# TRAINING 5-MINUTE OBSERVATION MODEL

[1/6] Loading training data...
✓ Loaded 322 days
Date range: 2025-01-20 to 2025-12-28

[2/6] Preparing features and target...
Total features: 51
Target: confirmed_high

[3/6] Splitting train/test sets (80/20 chronological)...
Training set: 257 days
Test set: 65 days
Test date range: 2025-10-22 to 2025-12-28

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
MAE: 0.045°F
RMSE: 0.059°F

Test Performance:
MAE: 0.818°F
RMSE: 1.081°F

[6/6] Saving model and outputs...
✓ Model saved to: outputs/model.pkl
✓ Feature importance saved to: outputs/feature_importance.csv

Top 10 Most Important Features: 43. forecast_ensemble_high_mean 0.1700 37. lag_10 0.1622 40. forecast_gfs_hrrr_high 0.1486 35. lag_3 0.1071 36. lag_5 0.0990 1. temp_max_so_far 0.0723 38. lag_20 0.0655 39. lag_50 0.0581 34. lag_1 0.0218 10. temp_mean_last_30min 0.0208
✓ Test predictions saved to: outputs/test_predictions.csv

Test Set Error Distribution:
Mean error: 0.28°F
Median abs error: 0.76°F
95th percentile abs error: 2.04°F
Max abs error: 2.98°F

Worst 5 Predictions:
date actual_high predicted_high error
2025-12-06 51.0 48.019428 -2.980572
2025-11-29 36.0 33.235111 -2.764889
2025-11-24 55.0 57.680965 2.680965
2025-12-18 45.0 47.084831 2.084831
2025-11-21 46.0 47.864750 1.864750

================================================================================
✓ TRAINING COMPLETE
================================================================================

Model Performance Summary:
Test MAE: 0.818°F
Test RMSE: 1.081°F

Outputs:

- outputs/model.pkl
- outputs/feature_importance.csv
- outputs/test_predictions.csv

Next step: Run predict_with_5min_model.py for real-time predictions
