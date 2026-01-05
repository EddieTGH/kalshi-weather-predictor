# python train_enhanced_model.py --cutoff_hour 8

ENHANCED NWS MODEL TRAINING
(With Forecasts + Weather Variables + Advanced Intraday Features)
Cutoff Hour: 8:00 Mountain Time
================================================================================

================================================================================
STEP 1: Loading Enhanced Training Data
================================================================================

Loading: data/cutoff_08hr/enhanced_training_data_cutoff_08hr.csv
Loaded 2,610 days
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

Initial data shape: (2610, 48)

Missing values in features:
temp_max_so_far: 30 (1.1%)
temp_min_morning: 30 (1.1%)
temp_mean_morning: 30 (1.1%)
temp_std_morning: 31 (1.2%)
temp_max_time: 31 (1.2%)
time_since_max: 31 (1.2%)
temp_at_cutoff: 31 (1.2%)
temp_mean_last_30min: 148 (5.7%)
temp_mean_last_60min: 139 (5.3%)
temp_change_last_30min: 153 (5.9%)
temp_change_last_60min: 141 (5.4%)
warming_rate_6to9am: 120 (4.6%)
warming_rate_9to12pm: 2610 (100.0%)
warming_acceleration: 2610 (100.0%)
max_hourly_warming_rate: 31 (1.2%)
temp_slope_recent: 120 (4.6%)
temp_curvature: 32 (1.2%)
temp_mean_6to9am: 118 (4.5%)
temp_mean_9to12pm: 2610 (100.0%)
temp_range_6to9am: 118 (4.5%)
temp_range_9to12pm: 2610 (100.0%)
temp_std_last_60min: 141 (5.4%)
temp_coefficient_variation: 31 (1.2%)
temp_at_6am: 146 (5.6%)
temp_at_7am: 149 (5.7%)
temp_at_8am: 148 (5.7%)
temp_at_9am: 2610 (100.0%)
temp_at_10am: 2610 (100.0%)
temp_at_11am: 2610 (100.0%)
tmax_lag_1d: 1 (0.0%)
tmax_lag_2d: 2 (0.1%)
tmax_lag_3d: 3 (0.1%)

Removing 7 features with 100% missing values (impossible for 8hr cutoff):
✗ warming_rate_9to12pm
✗ warming_acceleration
✗ temp_mean_9to12pm
✗ temp_range_9to12pm
✗ temp_at_9am
✗ temp_at_10am
✗ temp_at_11am

Final data shape: (2610, 41)
Features: 41
Rows: 2,610

✓ Keeping 191 rows (7.3%) with some missing features
XGBoost handles missing values natively

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 2,088 days
Date range: 2018-01-01 to 2024-04-10

Test set: 522 days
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
MAE: 1.26°F
RMSE: 1.60°F
R²: 0.9935

📊 Performance Comparison:
Baseline (temp only): MAE 2.65°F
Enhanced (forecasts+wx): MAE 1.26°F
Improvement: +52.4%

================================================================================
STEP 7: Feature Importance
================================================================================

Top 15 Features:
feature importance
forecast_gfs_seamless_high 0.973876
temp_at_8am 0.002143
temp_at_cutoff 0.001257
tmax_lag_1d 0.000992
temp_mean_last_30min 0.000896
temp_mean_last_60min 0.000853
temp_mean_morning 0.000824
forecast_gfs_seamless_low 0.000819
tmax_lag_3d 0.000817
month_sin 0.000782
day_of_year_cos 0.000773
day_of_year_sin 0.000752
num_temp_increases 0.000750
temp_std_morning 0.000740
temp_mean_6to9am 0.000716

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/20260102_024716_08hr/enhanced_predictions_w_accurate_forecasts_model_20260102_024716.pkl

✓ Model saved: outputs/20260102_024716_08hr/enhanced_predictions_w_accurate_forecasts_model_20260102_024716.pkl
✓ Feature importance saved: outputs/20260102_024716_08hr/enhanced_predictions_w_accurate_forecasts_importance_20260102_024716.csv
✓ Predictions saved: outputs/20260102_024716_08hr/enhanced_predictions_w_accurate_forecasts_predicts_20260102_024716.csv

================================================================================
✓ ENHANCED MODEL TRAINING COMPLETE!
================================================================================

🎯 Final Results:
Test MAE: 1.26°F
Improvement: +52.4% over baseline

✅ Forecast features used: 5

================================================================================
