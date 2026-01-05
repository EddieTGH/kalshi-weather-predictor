# python train_enhanced_model.py --cutoff_hour 10

ENHANCED NWS MODEL TRAINING
(With Forecasts + Weather Variables + Advanced Intraday Features)
Cutoff Hour: 10:00 Mountain Time
================================================================================

================================================================================
STEP 1: Loading Enhanced Training Data
================================================================================

Loading: data/cutoff_10hr/enhanced_training_data_cutoff_10hr.csv
Loaded 2,631 days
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

Initial data shape: (2631, 48)

Missing values in features:
temp_max_so_far: 27 (1.0%)
temp_min_morning: 27 (1.0%)
temp_mean_morning: 27 (1.0%)
temp_std_morning: 27 (1.0%)
temp_max_time: 27 (1.0%)
time_since_max: 27 (1.0%)
temp_at_cutoff: 27 (1.0%)
temp_mean_last_30min: 170 (6.5%)
temp_mean_last_60min: 161 (6.1%)
temp_change_last_30min: 174 (6.6%)
temp_change_last_60min: 163 (6.2%)
warming_rate_6to9am: 112 (4.3%)
warming_rate_9to12pm: 163 (6.2%)
warming_acceleration: 174 (6.6%)
max_hourly_warming_rate: 27 (1.0%)
temp_slope_recent: 140 (5.3%)
temp_curvature: 28 (1.1%)
temp_mean_6to9am: 111 (4.2%)
temp_mean_9to12pm: 161 (6.1%)
temp_range_6to9am: 111 (4.2%)
temp_range_9to12pm: 161 (6.1%)
temp_std_last_60min: 163 (6.2%)
temp_coefficient_variation: 27 (1.0%)
temp_at_6am: 167 (6.3%)
temp_at_7am: 170 (6.5%)
temp_at_8am: 153 (5.8%)
temp_at_9am: 158 (6.0%)
temp_at_10am: 170 (6.5%)
temp_at_11am: 2631 (100.0%)
tmax_lag_1d: 1 (0.0%)
tmax_lag_2d: 2 (0.1%)
tmax_lag_3d: 3 (0.1%)

Removing 1 features with 100% missing values (impossible for 10hr cutoff):
✗ temp_at_11am

Final data shape: (2631, 47)
Features: 47
Rows: 2,631

✓ Keeping 261 rows (9.9%) with some missing features
XGBoost handles missing values natively

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 2,104 days
Date range: 2018-01-01 to 2024-04-09

Test set: 527 days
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
MAE: 1.27°F
RMSE: 1.60°F
R²: 0.9935

📊 Performance Comparison:
Baseline (temp only): MAE 2.65°F
Enhanced (forecasts+wx): MAE 1.27°F
Improvement: +52.0%

================================================================================
STEP 7: Feature Importance
================================================================================

Top 15 Features:
feature importance
forecast_gfs_seamless_high 0.969588
temp_at_cutoff 0.002239
temp_at_10am 0.001929
temp_mean_last_60min 0.001839
month 0.001516
temp_mean_last_30min 0.000973
temp_at_9am 0.000892
forecast_gfs_seamless_low 0.000887
tmax_lag_3d 0.000881
num_temp_increases 0.000876
temp_max_so_far 0.000833
temp_range_9to12pm 0.000820
tmax_lag_1d 0.000790
temp_at_6am 0.000752
tmax_lag_2d 0.000695

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/20260102_020924_10hr/enhanced_predictions_w_accurate_forecasts_model_20260102_020924.pkl

✓ Model saved: outputs/20260102_020924_10hr/enhanced_predictions_w_accurate_forecasts_model_20260102_020924.pkl
✓ Feature importance saved: outputs/20260102_020924_10hr/enhanced_predictions_w_accurate_forecasts_importance_20260102_020924.csv
✓ Predictions saved: outputs/20260102_020924_10hr/enhanced_predictions_w_accurate_forecasts_predicts_20260102_020924.csv

================================================================================
✓ ENHANCED MODEL TRAINING COMPLETE!
================================================================================

🎯 Final Results:
Test MAE: 1.27°F
Improvement: +52.0% over baseline

✅ Forecast features used: 5

================================================================================
