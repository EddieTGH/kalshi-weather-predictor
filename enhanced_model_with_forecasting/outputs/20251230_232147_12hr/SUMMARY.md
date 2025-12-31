================================================================================
ENHANCED NWS MODEL TRAINING
(With Forecasts + Weather Variables)
================================================================================

================================================================================
STEP 1: Loading Enhanced Training Data
================================================================================

Loading: data/enhanced_training_data.csv
Loaded 2,635 days
Columns: 50

================================================================================
STEP 2: Defining Enhanced Features
================================================================================

Feature breakdown:
Temperature features: 6
Weather variables: 0
Forecast features: 5
GFS Seamless: 5
ICON Seamless: 0
GEM Seamless: 0
Ensemble: 0
Seasonal features: 7
Lag features: 3

Total features: 21

================================================================================
STEP 3: Preparing Data
================================================================================

Initial data shape: (2635, 21)

Missing values in features:
temp_max_so_far: 25 (0.9%)
temp_min_morning: 25 (0.9%)
temp_mean_morning: 25 (0.9%)
temp_std_morning: 25 (0.9%)
tmax_lag_1d: 1 (0.0%)
tmax_lag_2d: 2 (0.1%)
tmax_lag_3d: 3 (0.1%)

After removing missing values: (2607, 21)
Removed 28 rows

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 2,085 days
Date range: 2018-01-01 to 2024-04-08

Test set: 522 days
Date range: 2024-04-09 to 2025-12-28

================================================================================
STEP 5: Training Enhanced XGBoost Model
================================================================================

Training XGBoost...

XGBoost training complete!
✓ Training complete!

================================================================================
STEP 6: Evaluating Performance
================================================================================

Test Set Performance:
MAE: 1.21°F
RMSE: 1.52°F
R²: 0.9941

📊 Performance Comparison:
Baseline (temp only): MAE 2.65°F
Enhanced (forecasts+wx): MAE 1.21°F
Improvement: +54.3%

================================================================================
STEP 7: Feature Importance
================================================================================

Top 15 Features:
feature importance
forecast_gfs_seamless_high 0.986680
temp_max_so_far 0.002791
forecast_gfs_seamless_precip 0.000877
forecast_gfs_seamless_low 0.000743
tmax_lag_3d 0.000737
day_of_year_cos 0.000727
tmax_lag_1d 0.000688
temp_mean_morning 0.000680
tmax_lag_2d 0.000658
temp_trend 0.000649
day_of_year_sin 0.000564
num_obs_morning 0.000558
temp_std_morning 0.000522
day_of_year 0.000522
day_of_week 0.000494

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/20251230_232147/enhanced_predictions_w_accurate_forecasts_model_20251230_232147.pkl

✓ Model saved: outputs/20251230_232147/enhanced_predictions_w_accurate_forecasts_model_20251230_232147.pkl
✓ Feature importance saved: outputs/20251230_232147/enhanced_predictions_w_accurate_forecasts_importance_20251230_232147.csv
✓ Predictions saved: outputs/20251230_232147/enhanced_predictions_w_accurate_forecasts_predicts_20251230_232147.csv

================================================================================
✓ ENHANCED MODEL TRAINING COMPLETE!
================================================================================

🎯 Final Results:
Test MAE: 1.21°F
Improvement: +54.3% over baseline

✅ Forecast features used: 5
