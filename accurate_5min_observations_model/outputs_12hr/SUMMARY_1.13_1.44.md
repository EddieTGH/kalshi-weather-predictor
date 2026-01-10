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
MAE: 0.054°F
RMSE: 0.074°F

Test Performance:
MAE: 1.134°F
RMSE: 1.444°F

[6/6] Saving model and outputs...
✓ Model saved to: outputs/model.pkl
✓ Feature importance saved to: outputs/feature_importance.csv

Top 10 Most Important Features: 42. forecast_gfs_seamless_high 0.2148 37. lag_10 0.1986 38. lag_20 0.1321 34. lag_1 0.1187 39. lag_50 0.0846 40. forecast_gfs_hrrr_high 0.0833 43. forecast_ensemble_high_mean 0.0661 35. lag_3 0.0436 36. lag_5 0.0369 41. forecast_ncep_nbm_conus_high 0.0050
✓ Test predictions saved to: outputs/test_predictions.csv

Test Set Error Distribution:
Mean error: 0.60°F
Median abs error: 0.86°F
95th percentile abs error: 2.87°F
Max abs error: 4.54°F

Worst 5 Predictions:
date actual_high predicted_high error
2025-11-25 47.0 42.456989 -4.543011
2025-12-01 38.0 41.796890 3.796890
2025-12-09 61.0 63.876308 2.876308
2025-12-18 45.0 47.871685 2.871685
2025-11-21 46.0 48.855267 2.855267

================================================================================
✓ TRAINING COMPLETE
================================================================================

Model Performance Summary:
Test MAE: 1.134°F
Test RMSE: 1.444°F

Outputs:

- outputs/model.pkl
- outputs/feature_importance.csv
- outputs/test_predictions.csv

Next step: Run predict_with_5min_model.py for real-time prediction
