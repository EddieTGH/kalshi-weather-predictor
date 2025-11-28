================================================================================
ENHANCED NWS MODEL TRAINING
(With Forecasts + Weather Variables)
================================================================================

================================================================================
STEP 1: Loading Enhanced Training Data
================================================================================

Loading: data/enhanced_training_data.csv
Loaded 1,089 days
Columns: 47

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
Forecast features: 19
GFS Seamless: 5
ICON Seamless: 5
GEM Seamless: 5
Ensemble: 4
Seasonal features: 7
Lag features: 3

Total features: 42

================================================================================
STEP 3: Preparing Data
================================================================================

Initial data shape: (1089, 42)

Missing values in features:
forecast_gem_seamless_high: 15 (1.4%)
forecast_gem_seamless_low: 15 (1.4%)
forecast_gem_seamless_precip: 16 (1.5%)
forecast_gem_seamless_weather_code: 15 (1.4%)
forecast_gem_seamless_wind: 15 (1.4%)
tmax_lag_1d: 1 (0.1%)
tmax_lag_2d: 2 (0.2%)
tmax_lag_3d: 3 (0.3%)

After removing missing values: (1069, 42)
Removed 20 rows

================================================================================
STEP 4: Creating Train/Test Split
================================================================================

Train set: 855 days
Date range: 2022-11-29 to 2025-04-17

Test set: 214 days
Date range: 2025-04-18 to 2025-11-25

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
MAE: 1.42°F
RMSE: 1.74°F
R²: 0.9832

📊 Performance Comparison:
Baseline (temp only): MAE 2.65°F
Enhanced (forecasts+wx): MAE 1.42°F
Improvement: +46.3%

================================================================================
STEP 7: Feature Importance
================================================================================

Top 15 Features:
feature importance
forecast_gfs_seamless_high 0.829204
forecast_ensemble_high_mean 0.103290
forecast_gem_seamless_high 0.026806
forecast_icon_seamless_high 0.023891
temp_max_so_far 0.006687
month_sin 0.000576
forecast_gfs_seamless_low 0.000509
day_of_year_sin 0.000452
tmax_lag_1d 0.000418
p01i_sum 0.000385
forecast_gfs_seamless_weather_code 0.000382
forecast_gem_seamless_weather_code 0.000373
forecast_ensemble_high_std 0.000364
forecast_icon_seamless_low 0.000362
forecast_icon_seamless_weather_code 0.000361

================================================================================
STEP 8: Saving Results
================================================================================
Model saved to: outputs/20251128_173314/enhanced_predictions_w_accurate_forecasts_model_20251128_173314.pkl

✓ Model saved: outputs/20251128_173314/enhanced_predictions_w_accurate_forecasts_model_20251128_173314.pkl
✓ Feature importance saved: outputs/20251128_173314/enhanced_predictions_w_accurate_forecasts_importance_20251128_173314.csv
✓ Predictions saved: outputs/20251128_173314/enhanced_predictions_w_accurate_forecasts_predicts_20251128_173314.csv

================================================================================
✓ ENHANCED MODEL TRAINING COMPLETE!
================================================================================

🎯 Final Results:
Test MAE: 1.42°F
Improvement: +46.3% over baseline

✅ Forecast features used: 19
✅ Weather features used: 7

================================================================================
