# python train_enhanced_model.py --cutoff_hour 14

ENHANCED NWS MODEL TRAINING
(With Forecasts + Weather Variables + Advanced Intraday Features)
Cutoff Hour: 14:00 Mountain Time
================================================================================

================================================================================
STEP 1: Loading Enhanced Training Data
================================================================================

Loading: data/cutoff_14hr/enhanced_training_data_cutoff_14hr.csv
Loaded 2,640 days
Columns: 50

================================================================================
STEP 2: Defining Enhanced Features
================================================================================

Feature breakdown:
Basic temperature features: 6
Advanced intraday features: 27
Weather variables: 0
Forecast features: 5
GFS Seamless: 5
ICON Seamless: 0
GEM Seamless: 0
Ensemble: 0
Seasonal features: 7
Lag features: 3

Total features: 48

================================================================================
STEP 3: Preparing Data
================================================================================

Initial data shape: (2640, 48)

Missing values in features:
temp_max_so_far: 23 (0.9%)
temp_min_morning: 23 (0.9%)
temp_mean_morning: 23 (0.9%)
temp_std_morning: 23 (0.9%)
temp_max_time: 23 (0.9%)
time_since_max: 23 (0.9%)
temp_at_cutoff: 23 (0.9%)
temp_mean_last_30min: 186 (7.0%)
temp_mean_last_60min: 184 (7.0%)
temp_change_last_30min: 188 (7.1%)
temp_change_last_60min: 184 (7.0%)
warming_rate_6to9am: 121 (4.6%)
warming_rate_9to12pm: 122 (4.6%)
warming_acceleration: 163 (6.2%)
max_hourly_warming_rate: 23 (0.9%)
temp_slope_recent: 175 (6.6%)
temp_curvature: 24 (0.9%)
temp_mean_6to9am: 120 (4.5%)
temp_mean_9to12pm: 121 (4.6%)
temp_range_6to9am: 120 (4.5%)
temp_range_9to12pm: 121 (4.6%)
temp_std_last_60min: 184 (7.0%)
temp_coefficient_variation: 23 (0.9%)
temp_at_6am: 176 (6.7%)
temp_at_7am: 179 (6.8%)
temp_at_8am: 162 (6.1%)
temp_at_9am: 167 (6.3%)
temp_at_10am: 169 (6.4%)
temp_at_11am: 179 (6.8%)
tmax_lag_1d: 1 (0.0%)
tmax_lag_2d: 2 (0.1%)
tmax_lag_3d: 3 (0.1%)

Final data shape: (2640, 48)
Features: 48
Rows: 2,640

✓ Keeping 332 rows (12.6%) with some missing features
XGBoost handles missing values natively

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 2,112 days
Date range: 2018-01-01 to 2024-04-08

Test set: 528 days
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
MAE: 1.01°F
RMSE: 1.28°F
R²: 0.9958

📊 Performance Comparison:
Baseline (temp only): MAE 2.65°F
Enhanced (forecasts+wx): MAE 1.01°F
Improvement: +61.7%

================================================================================
STEP 7: Feature Importance
================================================================================

Top 15 Features:
feature importance
forecast_gfs_seamless_high 0.970269
temp_max_so_far 0.005413
temp_mean_last_60min 0.005118
temp_mean_last_30min 0.002539
month 0.002172
temp_at_cutoff 0.001755
temp_mean_9to12pm 0.001273
forecast_gfs_seamless_low 0.000806
temp_mean_morning 0.000677
day_of_year_cos 0.000551
temp_std_last_60min 0.000497
temp_coefficient_variation 0.000395
tmax_lag_1d 0.000376
temp_at_9am 0.000360
temp_change_last_60min 0.000342

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/20260102_020538_14hr/enhanced_predictions_w_accurate_forecasts_model_20260102_020538.pkl

✓ Model saved: outputs/20260102_020538_14hr/enhanced_predictions_w_accurate_forecasts_model_20260102_020538.pkl
✓ Feature importance saved: outputs/20260102_020538_14hr/enhanced_predictions_w_accurate_forecasts_importance_20260102_020538.csv
✓ Predictions saved: outputs/20260102_020538_14hr/enhanced_predictions_w_accurate_forecasts_predicts_20260102_020538.csv

================================================================================
✓ ENHANCED MODEL TRAINING COMPLETE!
================================================================================

🎯 Final Results:
Test MAE: 1.01°F
Improvement: +61.7% over baseline

✅ Forecast features used: 5

================================================================================
