# python train_enhanced_model.py --cutoff_hour 13

ENHANCED NWS MODEL TRAINING
(With Forecasts + Weather Variables + Advanced Intraday Features)
Cutoff Hour: 13:00 Mountain Time
================================================================================

================================================================================
STEP 1: Loading Enhanced Training Data
================================================================================

Loading: data/cutoff_13hr/enhanced_training_data_cutoff_13hr.csv
Loaded 2,638 days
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

Initial data shape: (2638, 48)

Missing values in features:
temp_max_so_far: 25 (0.9%)
temp_min_morning: 25 (0.9%)
temp_mean_morning: 25 (0.9%)
temp_std_morning: 25 (0.9%)
temp_max_time: 25 (0.9%)
time_since_max: 25 (0.9%)
temp_at_cutoff: 25 (0.9%)
temp_mean_last_30min: 189 (7.2%)
temp_mean_last_60min: 186 (7.1%)
temp_change_last_30min: 192 (7.3%)
temp_change_last_60min: 188 (7.1%)
warming_rate_6to9am: 119 (4.5%)
warming_rate_9to12pm: 132 (5.0%)
warming_acceleration: 163 (6.2%)
max_hourly_warming_rate: 25 (0.9%)
temp_slope_recent: 171 (6.5%)
temp_curvature: 25 (0.9%)
temp_mean_6to9am: 118 (4.5%)
temp_mean_9to12pm: 131 (5.0%)
temp_range_6to9am: 118 (4.5%)
temp_range_9to12pm: 131 (5.0%)
temp_std_last_60min: 188 (7.1%)
temp_coefficient_variation: 25 (0.9%)
temp_at_6am: 174 (6.6%)
temp_at_7am: 177 (6.7%)
temp_at_8am: 160 (6.1%)
temp_at_9am: 165 (6.3%)
temp_at_10am: 167 (6.3%)
temp_at_11am: 177 (6.7%)
tmax_lag_1d: 1 (0.0%)
tmax_lag_2d: 2 (0.1%)
tmax_lag_3d: 3 (0.1%)

Final data shape: (2638, 48)
Features: 48
Rows: 2,638

✓ Keeping 322 rows (12.2%) with some missing features
XGBoost handles missing values natively

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 2,110 days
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
MAE: 1.09°F
RMSE: 1.36°F
R²: 0.9953

📊 Performance Comparison:
Baseline (temp only): MAE 2.65°F
Enhanced (forecasts+wx): MAE 1.09°F
Improvement: +59.0%

================================================================================
STEP 7: Feature Importance
================================================================================

Top 15 Features:
feature importance
forecast_gfs_seamless_high 0.968425
temp_at_cutoff 0.005209
temp_max_so_far 0.003779
temp_mean_last_60min 0.002853
temp_mean_last_30min 0.002816
month 0.001491
temp_coefficient_variation 0.000903
temp_mean_9to12pm 0.000867
forecast_gfs_seamless_low 0.000776
temp_std_last_60min 0.000597
day_of_year_cos 0.000559
temp_at_11am 0.000552
temp_at_10am 0.000551
tmax_lag_1d 0.000463
temp_at_9am 0.000460

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/20251231_033318_13hr/enhanced_predictions_w_accurate_forecasts_model_20251231_033318.pkl

✓ Model saved: outputs/20251231_033318_13hr/enhanced_predictions_w_accurate_forecasts_model_20251231_033318.pkl
✓ Feature importance saved: outputs/20251231_033318_13hr/enhanced_predictions_w_accurate_forecasts_importance_20251231_033318.csv
✓ Predictions saved: outputs/20251231_033318_13hr/enhanced_predictions_w_accurate_forecasts_predicts_20251231_033318.csv

================================================================================
✓ ENHANCED MODEL TRAINING COMPLETE!
================================================================================

🎯 Final Results:
Test MAE: 1.09°F
Improvement: +59.0% over baseline

✅ Forecast features used: 5

================================================================================
