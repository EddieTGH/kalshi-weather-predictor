# python train_enhanced_model.py --cutoff_hour 9

ENHANCED NWS MODEL TRAINING
(With Forecasts + Weather Variables + Advanced Intraday Features)
Cutoff Hour: 9:00 Mountain Time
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

Initial data shape: (2622, 48)

Missing values in features:
temp_max_so_far: 27 (1.0%)
temp_min_morning: 27 (1.0%)
temp_mean_morning: 27 (1.0%)
temp_std_morning: 27 (1.0%)
temp_max_time: 27 (1.0%)
time_since_max: 27 (1.0%)
temp_at_cutoff: 27 (1.0%)
temp_mean_last_30min: 158 (6.0%)
temp_mean_last_60min: 144 (5.5%)
temp_change_last_30min: 164 (6.3%)
temp_change_last_60min: 146 (5.6%)
warming_rate_6to9am: 103 (3.9%)
warming_rate_9to12pm: 2622 (100.0%)
warming_acceleration: 2622 (100.0%)
max_hourly_warming_rate: 27 (1.0%)
temp_slope_recent: 121 (4.6%)
temp_curvature: 29 (1.1%)
temp_mean_6to9am: 102 (3.9%)
temp_mean_9to12pm: 2622 (100.0%)
temp_range_6to9am: 102 (3.9%)
temp_range_9to12pm: 2622 (100.0%)
temp_std_last_60min: 146 (5.6%)
temp_coefficient_variation: 27 (1.0%)
temp_at_6am: 158 (6.0%)
temp_at_7am: 161 (6.1%)
temp_at_8am: 144 (5.5%)
temp_at_9am: 158 (6.0%)
temp_at_10am: 2622 (100.0%)
temp_at_11am: 2622 (100.0%)
tmax_lag_1d: 1 (0.0%)
tmax_lag_2d: 2 (0.1%)
tmax_lag_3d: 3 (0.1%)

Removing 6 features with 100% missing values (impossible for 9hr cutoff):
✗ warming_rate_9to12pm
✗ warming_acceleration
✗ temp_mean_9to12pm
✗ temp_range_9to12pm
✗ temp_at_10am
✗ temp_at_11am

Final data shape: (2622, 42)
Features: 42
Rows: 2,622

✓ Keeping 233 rows (8.9%) with some missing features
XGBoost handles missing values natively

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 2,097 days
Date range: 2018-01-01 to 2024-04-10

Test set: 525 days
Date range: 2024-04-11 to 2025-12-28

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
MAE: 1.27°F
RMSE: 1.62°F
R²: 0.9933

📊 Performance Comparison:
Baseline (temp only): MAE 2.65°F
Enhanced (forecasts+wx): MAE 1.27°F
Improvement: +52.0%

================================================================================
STEP 7: Feature Importance
================================================================================

Top 15 Features:
feature importance
forecast_gfs_seamless_high 0.971372
temp_at_cutoff 0.003647
temp_at_9am 0.001180
temp_mean_last_30min 0.001170
temp_mean_morning 0.001138
forecast_gfs_seamless_low 0.001092
temp_at_6am 0.000895
tmax_lag_1d 0.000859
tmax_lag_3d 0.000844
max_hourly_warming_rate 0.000814
temp_mean_last_60min 0.000805
is_still_rising 0.000791
num_temp_increases 0.000770
temp_at_7am 0.000748
day_of_year_cos 0.000724

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/20251231_005749_09hr/enhanced_predictions_w_accurate_forecasts_model_20251231_005749.pkl

✓ Model saved: outputs/20251231_005749_09hr/enhanced_predictions_w_accurate_forecasts_model_20251231_005749.pkl
✓ Feature importance saved: outputs/20251231_005749_09hr/enhanced_predictions_w_accurate_forecasts_importance_20251231_005749.csv
✓ Predictions saved: outputs/20251231_005749_09hr/enhanced_predictions_w_accurate_forecasts_predicts_20251231_005749.csv

================================================================================
✓ ENHANCED MODEL TRAINING COMPLETE!
================================================================================

🎯 Final Results:
Test MAE: 1.27°F
Improvement: +52.0% over baseline

✅ Forecast features used: 5

================================================================================
