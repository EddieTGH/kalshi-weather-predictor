# python train_enhanced_model.py --cutoff_hour 11

ENHANCED NWS MODEL TRAINING
(With Forecasts + Weather Variables + Advanced Intraday Features)
Cutoff Hour: 11:00 Mountain Time
================================================================================

================================================================================
STEP 1: Loading Enhanced Training Data
================================================================================

Loading: data/cutoff_11hr/enhanced_training_data_cutoff_11hr.csv
Loaded 2,633 days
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

Initial data shape: (2633, 48)

Missing values in features:
temp_max_so_far: 24 (0.9%)
temp_min_morning: 24 (0.9%)
temp_mean_morning: 24 (0.9%)
temp_std_morning: 24 (0.9%)
temp_max_time: 24 (0.9%)
time_since_max: 24 (0.9%)
temp_at_cutoff: 24 (0.9%)
temp_mean_last_30min: 177 (6.7%)
temp_mean_last_60min: 166 (6.3%)
temp_change_last_30min: 182 (6.9%)
temp_change_last_60min: 168 (6.4%)
warming_rate_6to9am: 114 (4.3%)
warming_rate_9to12pm: 150 (5.7%)
warming_acceleration: 170 (6.5%)
max_hourly_warming_rate: 24 (0.9%)
temp_slope_recent: 150 (5.7%)
temp_curvature: 24 (0.9%)
temp_mean_6to9am: 113 (4.3%)
temp_mean_9to12pm: 148 (5.6%)
temp_range_6to9am: 113 (4.3%)
temp_range_9to12pm: 148 (5.6%)
temp_std_last_60min: 168 (6.4%)
temp_coefficient_variation: 24 (0.9%)
temp_at_6am: 169 (6.4%)
temp_at_7am: 172 (6.5%)
temp_at_8am: 155 (5.9%)
temp_at_9am: 160 (6.1%)
temp_at_10am: 162 (6.2%)
temp_at_11am: 177 (6.7%)
tmax_lag_1d: 1 (0.0%)
tmax_lag_2d: 2 (0.1%)
tmax_lag_3d: 3 (0.1%)

Final data shape: (2633, 48)
Features: 48
Rows: 2,633

✓ Keeping 285 rows (10.8%) with some missing features
XGBoost handles missing values natively

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 2,106 days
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
MAE: 1.19°F
RMSE: 1.52°F
R²: 0.9941

📊 Performance Comparison:
Baseline (temp only): MAE 2.65°F
Enhanced (forecasts+wx): MAE 1.19°F
Improvement: +55.1%

================================================================================
STEP 7: Feature Importance
================================================================================

Top 15 Features:
feature importance
forecast_gfs_seamless_high 0.967869
temp_at_cutoff 0.003734
temp_at_11am 0.002776
temp_mean_last_30min 0.002115
month 0.001090
forecast_gfs_seamless_low 0.001050
temp_mean_last_60min 0.001033
temp_mean_morning 0.001024
temp_at_9am 0.000919
temp_mean_9to12pm 0.000852
forecast_gfs_seamless_precip 0.000761
tmax_lag_1d 0.000758
temp_max_so_far 0.000753
is_still_rising 0.000741
num_temp_increases 0.000713

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/20251231_033154_11hr/enhanced_predictions_w_accurate_forecasts_model_20251231_033154.pkl

✓ Model saved: outputs/20251231_033154_11hr/enhanced_predictions_w_accurate_forecasts_model_20251231_033154.pkl
✓ Feature importance saved: outputs/20251231_033154_11hr/enhanced_predictions_w_accurate_forecasts_importance_20251231_033154.csv
✓ Predictions saved: outputs/20251231_033154_11hr/enhanced_predictions_w_accurate_forecasts_predicts_20251231_033154.csv

================================================================================
✓ ENHANCED MODEL TRAINING COMPLETE!
================================================================================

🎯 Final Results:
Test MAE: 1.19°F
Improvement: +55.1% over baseline

✅ Forecast features used: 5

================================================================================
