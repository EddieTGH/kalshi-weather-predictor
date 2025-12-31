python train_enhanced_model.py --cutoff_hour
7
================================================================================
ENHANCED NWS MODEL TRAINING
(With Forecasts + Weather Variables + Advanced Intraday Features)
Cutoff Hour: 7:00 Mountain Time
================================================================================

================================================================================
STEP 1: Loading Enhanced Training Data
================================================================================

Loading: data/cutoff_07hr/enhanced_training_data_cutoff_07hr.csv
Loaded 2,595 days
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

Initial data shape: (2595, 48)

Missing values in features:
temp_max_so_far: 30 (1.2%)
temp_min_morning: 30 (1.2%)
temp_mean_morning: 30 (1.2%)
temp_std_morning: 32 (1.2%)
temp_max_time: 32 (1.2%)
time_since_max: 32 (1.2%)
temp_at_cutoff: 32 (1.2%)
temp_mean_last_30min: 143 (5.5%)
temp_mean_last_60min: 132 (5.1%)
temp_change_last_30min: 144 (5.5%)
temp_change_last_60min: 133 (5.1%)
warming_rate_6to9am: 133 (5.1%)
warming_rate_9to12pm: 2595 (100.0%)
warming_acceleration: 2595 (100.0%)
max_hourly_warming_rate: 32 (1.2%)
temp_slope_recent: 120 (4.6%)
temp_curvature: 33 (1.3%)
temp_mean_6to9am: 132 (5.1%)
temp_mean_9to12pm: 2595 (100.0%)
temp_range_6to9am: 132 (5.1%)
temp_range_9to12pm: 2595 (100.0%)
temp_std_last_60min: 133 (5.1%)
temp_coefficient_variation: 32 (1.2%)
temp_at_6am: 131 (5.0%)
temp_at_7am: 143 (5.5%)
temp_at_8am: 2595 (100.0%)
temp_at_9am: 2595 (100.0%)
temp_at_10am: 2595 (100.0%)
temp_at_11am: 2595 (100.0%)
tmax_lag_1d: 1 (0.0%)
tmax_lag_2d: 2 (0.1%)
tmax_lag_3d: 3 (0.1%)

Removing 8 features with 100% missing values (impossible for 7hr cutoff):
✗ warming_rate_9to12pm
✗ warming_acceleration
✗ temp_mean_9to12pm
✗ temp_range_9to12pm
✗ temp_at_8am
✗ temp_at_9am
✗ temp_at_10am
✗ temp_at_11am

Final data shape: (2595, 40)
Features: 40
Rows: 2,595

✓ Keeping 155 rows (6.0%) with some missing features
XGBoost handles missing values natively

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 2,076 days
Date range: 2018-01-01 to 2024-04-07

Test set: 519 days
Date range: 2024-04-08 to 2025-12-28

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
RMSE: 1.62°F
R²: 0.9933

📊 Performance Comparison:
Baseline (temp only): MAE 2.65°F
Enhanced (forecasts+wx): MAE 1.28°F
Improvement: +51.6%

================================================================================
STEP 7: Feature Importance
================================================================================

Top 15 Features:
feature importance
forecast_gfs_seamless_high 0.975827
forecast_gfs_seamless_low 0.001459
temp_at_cutoff 0.001166
tmax_lag_1d 0.001106
temp_mean_last_60min 0.000940
tmax_lag_3d 0.000906
temp_at_7am 0.000886
day_of_year_cos 0.000861
num_temp_increases 0.000842
temp_mean_morning 0.000807
tmax_lag_2d 0.000792
temp_max_so_far 0.000739
forecast_gfs_seamless_precip 0.000721
day_of_year_sin 0.000715
temp_slope_recent 0.000657

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/20251231_010257_07hr/enhanced_predictions_w_accurate_forecasts_model_20251231_010257.pkl

✓ Model saved: outputs/20251231_010257_07hr/enhanced_predictions_w_accurate_forecasts_model_20251231_010257.pkl
✓ Feature importance saved: outputs/20251231_010257_07hr/enhanced_predictions_w_accurate_forecasts_importance_20251231_010257.csv
✓ Predictions saved: outputs/20251231_010257_07hr/enhanced_predictions_w_accurate_forecasts_predicts_20251231_010257.csv

================================================================================
✓ ENHANCED MODEL TRAINING COMPLETE!
================================================================================

🎯 Final Results:
Test MAE: 1.28°F
Improvement: +51.6% over baseline

✅ Forecast features used: 5
