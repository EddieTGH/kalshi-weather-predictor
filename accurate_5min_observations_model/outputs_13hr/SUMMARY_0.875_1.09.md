# python train_5min_model.py

# TRAINING 5-MINUTE OBSERVATION MODEL

[1/6] Loading training data...
✓ Loaded 330 days
Date range: 2025-01-20 to 2025-12-28

[2/6] Preparing features and target...
Total features: 51
Target: confirmed_high

[3/6] Splitting train/test sets (80/20 chronological)...
Training set: 264 days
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
RMSE: 0.065°F

Test Performance:
MAE: 0.875°F
RMSE: 1.089°F

[6/6] Saving model and outputs...
✓ Model saved to: outputs/model.pkl
✓ Feature importance saved to: outputs/feature_importance.csv

Top 10 Most Important Features: 42. forecast_gfs_seamless_high 0.2366 39. lag_50 0.2146 40. forecast_gfs_hrrr_high 0.1290 43. forecast_ensemble_high_mean 0.1140 36. lag_5 0.0845 34. lag_1 0.0752 38. lag_20 0.0482 35. lag_3 0.0242 37. lag_10 0.0170 41. forecast_ncep_nbm_conus_high 0.0144
✓ Test predictions saved to: outputs/test_predictions.csv

Test Set Error Distribution:
Mean error: 0.31°F
Median abs error: 0.76°F
95th percentile abs error: 1.90°F
Max abs error: 2.77°F

Worst 5 Predictions:
date actual_high predicted_high error
2025-11-20 47.0 49.765003 2.765003
2025-11-25 47.0 44.555950 -2.444050
2025-11-30 25.0 26.985170 1.985170
2025-12-22 76.0 77.902779 1.902779
2025-12-09 61.0 62.890636 1.890636

================================================================================
✓ TRAINING COMPLETE
================================================================================

Model Performance Summary:
Test MAE: 0.875°F
Test RMSE: 1.089°F

Outputs:

- outputs/model.pkl
- outputs/feature_importance.csv
- outputs/test_predictions.csv

Next step: Run predict_with_5min_model.py for real-time predictions
