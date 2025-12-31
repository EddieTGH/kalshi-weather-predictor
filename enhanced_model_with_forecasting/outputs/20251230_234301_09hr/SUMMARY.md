# python train_enhanced_model.py

ENHANCED NWS MODEL TRAINING
(With Forecasts + Weather Variables)
================================================================================

================================================================================
STEP 1: Loading Enhanced Training Data
================================================================================

Loading: data/cutoff_09hr/enhanced_training_data_cutoff_09hr.csv
Loaded 2,622 days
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

Initial data shape: (2622, 21)

Missing values in features:
temp_max_so_far: 27 (1.0%)
temp_min_morning: 27 (1.0%)
temp_mean_morning: 27 (1.0%)
temp_std_morning: 27 (1.0%)
tmax_lag_1d: 1 (0.0%)
tmax_lag_2d: 2 (0.1%)
tmax_lag_3d: 3 (0.1%)

After removing missing values: (2592, 21)
Removed 30 rows

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 2,073 days
Date range: 2018-01-01 to 2024-04-09

Test set: 519 days
Date range: 2024-04-10 to 2025-12-28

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
MAE: 1.28°F
RMSE: 1.60°F
R²: 0.9935

📊 Performance Comparison:
Baseline (temp only): MAE 2.65°F
Enhanced (forecasts+wx): MAE 1.28°F
Improvement: +51.8%

================================================================================
STEP 7: Feature Importance
================================================================================

Top 15 Features:
feature importance
forecast_gfs_seamless_high 0.986159
forecast_gfs_seamless_low 0.001234
tmax_lag_1d 0.000917
tmax_lag_3d 0.000884
temp_mean_morning 0.000816
day_of_year_cos 0.000749
tmax_lag_2d 0.000719
day_of_year_sin 0.000698
temp_max_so_far 0.000693
month_sin 0.000692
temp_trend 0.000683
forecast_gfs_seamless_precip 0.000671
forecast_gfs_seamless_weather_code 0.000668
day_of_week 0.000623
month_cos 0.000591

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/20251230_234301/enhanced_predictions_w_accurate_forecasts_model_20251230_234301.pkl

✓ Model saved: outputs/20251230_234301/enhanced_predictions_w_accurate_forecasts_model_20251230_234301.pkl
✓ Feature importance saved: outputs/20251230_234301/enhanced_predictions_w_accurate_forecasts_importance_20251230_234301.csv
✓ Predictions saved: outputs/20251230_234301/enhanced_predictions_w_accurate_forecasts_predicts_20251230_234301.csv

================================================================================
✓ ENHANCED MODEL TRAINING COMPLETE!
================================================================================

🎯 Final Results:
Test MAE: 1.28°F
Improvement: +51.8% over baseline

✅ Forecast features used: 5
