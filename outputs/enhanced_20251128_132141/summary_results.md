================================================================================
ENHANCED NWS MODEL TRAINING
(With Forecasts + Weather Variables)
================================================================================

================================================================================
STEP 1: Loading Enhanced Training Data
================================================================================

Loading: data/enhanced_training_data.csv
Loaded 1,089 days
Columns: 29

================================================================================
STEP 2: Defining Enhanced Features
================================================================================

Feature breakdown:
Temperature features: 6
Weather variables: 7
✓ dwpf_mean
✓ dwpf_min
✓ dwpf_max
✓ sknt_mean
✓ sknt_max
✓ relh_mean
✓ p01i_sum
Forecast features: 4
✓ forecast_high
✓ forecast_low
✓ forecast_precip
✓ forecast_wind
Seasonal features: 4
Lag features: 3

Total features: 24

================================================================================
STEP 3: Preparing Data
================================================================================

Initial data shape: (1089, 24)

Missing values in features:
tmax_lag_1d: 1 (0.1%)
tmax_lag_2d: 2 (0.2%)
tmax_lag_3d: 3 (0.3%)

After removing missing values: (1085, 24)
Removed 4 rows

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 868 days
Date range: 2022-11-29 to 2025-04-14

Test set: 217 days
Date range: 2025-04-15 to 2025-11-25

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
MAE: 2.05°F
RMSE: 2.56°F
R²: 0.9629

📊 Performance Comparison:
Baseline (temp only): MAE 2.65°F
Enhanced (forecasts+wx): MAE 2.05°F
Improvement: +22.7%

================================================================================
STEP 7: Feature Importance
================================================================================

Top 15 Features:
feature importance
forecast_high 0.867055
temp_max_so_far 0.111497
dwpf_max 0.002642
day_of_year_cos 0.001628
temp_trend 0.001456
day_of_year_sin 0.001218
p01i_sum 0.001214
tmax_lag_1d 0.001141
temp_mean_morning 0.001102
temp_std_morning 0.000985
forecast_low 0.000896
sknt_max 0.000844
tmax_lag_3d 0.000819
tmax_lag_2d 0.000813
forecast_precip 0.000803

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/enhanced_model_20251128_132141.pkl

✓ Model saved: outputs/enhanced_model_20251128_132141.pkl
✓ Feature importance saved: outputs/enhanced_importance_20251128_132141.csv
✓ Predictions saved: outputs/enhanced_predictions_20251128_132141.csv

================================================================================
✓ ENHANCED MODEL TRAINING COMPLETE!
================================================================================

🎯 Final Results:
Test MAE: 2.05°F
Improvement: +22.7% over baseline

✅ Forecast features used: 4
✅ Weather features used: 7

================================================================================
