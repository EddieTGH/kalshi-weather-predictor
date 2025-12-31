# python train_enhanced_model.py --cutoff_hour 12

ENHANCED NWS MODEL TRAINING
(With Forecasts + Weather Variables + Advanced Intraday Features)
Cutoff Hour: 12:00 Mountain Time
================================================================================

================================================================================
STEP 1: Loading Enhanced Training Data
================================================================================

Loading: data/cutoff_12hr/enhanced_training_data_cutoff_12hr.csv
Loaded 2,635 days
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

Initial data shape: (2635, 48)

Missing values in features:
temp_max_so_far: 25 (0.9%)
temp_min_morning: 25 (0.9%)
temp_mean_morning: 25 (0.9%)
temp_std_morning: 25 (0.9%)
temp_max_time: 25 (0.9%)
time_since_max: 25 (0.9%)
temp_at_cutoff: 25 (0.9%)
temp_mean_last_30min: 186 (7.1%)
temp_mean_last_60min: 182 (6.9%)
temp_change_last_30min: 188 (7.1%)
temp_change_last_60min: 184 (7.0%)
warming_rate_6to9am: 116 (4.4%)
warming_rate_9to12pm: 142 (5.4%)
warming_acceleration: 167 (6.3%)
max_hourly_warming_rate: 25 (0.9%)
temp_slope_recent: 157 (6.0%)
temp_curvature: 26 (1.0%)
temp_mean_6to9am: 115 (4.4%)
temp_mean_9to12pm: 140 (5.3%)
temp_range_6to9am: 115 (4.4%)
temp_range_9to12pm: 140 (5.3%)
temp_std_last_60min: 184 (7.0%)
temp_coefficient_variation: 25 (0.9%)
temp_at_6am: 171 (6.5%)
temp_at_7am: 174 (6.6%)
temp_at_8am: 157 (6.0%)
temp_at_9am: 162 (6.1%)
temp_at_10am: 164 (6.2%)
temp_at_11am: 174 (6.6%)
tmax_lag_1d: 1 (0.0%)
tmax_lag_2d: 2 (0.1%)
tmax_lag_3d: 3 (0.1%)

Final data shape: (2635, 48)
Features: 48
Rows: 2,635

✓ Keeping 303 rows (11.5%) with some missing features
XGBoost handles missing values natively

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 2,108 days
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
MAE: 1.15°F
RMSE: 1.46°F
R²: 0.9945

📊 Performance Comparison:
Baseline (temp only): MAE 2.65°F
Enhanced (forecasts+wx): MAE 1.15°F
Improvement: +56.4%

================================================================================
STEP 7: Feature Importance
================================================================================

Top 15 Features:
feature importance
forecast_gfs_seamless_high 0.970423
temp_mean_last_30min 0.003662
temp_max_so_far 0.002208
temp_at_cutoff 0.001692
temp_mean_9to12pm 0.001409
temp_at_11am 0.001112
temp_mean_last_60min 0.001099
temp_mean_morning 0.001052
forecast_gfs_seamless_precip 0.000908
forecast_gfs_seamless_low 0.000885
month_cos 0.000755
temp_at_10am 0.000735
temp_at_9am 0.000695
tmax_lag_1d 0.000645
day_of_year_cos 0.000634

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/20251231_010748_12hr/enhanced_predictions_w_accurate_forecasts_model_20251231_010748.pkl

✓ Model saved: outputs/20251231_010748_12hr/enhanced_predictions_w_accurate_forecasts_model_20251231_010748.pkl
✓ Feature importance saved: outputs/20251231_010748_12hr/enhanced_predictions_w_accurate_forecasts_importance_20251231_010748.csv
✓ Predictions saved: outputs/20251231_010748_12hr/enhanced_predictions_w_accurate_forecasts_predicts_20251231_010748.csv

================================================================================
✓ ENHANCED MODEL TRAINING COMPLETE!
================================================================================

🎯 Final Results:
Test MAE: 1.15°F
Improvement: +56.4% over baseline

✅ Forecast features used: 5

================================================================================
